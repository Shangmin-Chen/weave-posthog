"""Phase 2: score and rank engineers from Phase 1 GitHub extracts."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pathspec import GitIgnoreSpec

ROOT = Path(__file__).resolve().parent.parent
DATA_IN = ROOT / "phase1_pull" / "data"
DATA_OUT = ROOT / "phase2_score" / "data"

EXPLICIT_BOTS = {
    "dependabot",
    "renovate",
    "github-actions",
    "scheduled-actions-posthog",
    "deployment-status-posthog",
    "greptile-apps",
    "chatgpt-codex-connector",
    "copilot-pull-request-reviewer",
    "claude",
}

NON_CODE_EXTS = (".md", ".mdx")
LOCKFILES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    "Cargo.lock",
}

STATE_PRI = {
    "CHANGES_REQUESTED": 4,
    "APPROVED": 3,
    "COMMENTED": 2,
    "DISMISSED": 1,
}

WEIGHTS = {
    "inbound_mentions": 0.30,
    "distinct_authors_reviewed": 0.25,
    "lines_shipped": 0.20,
    "strict_codeowners_touches": 0.15,
    "revert_rate_inverted": 0.10,
}

SPRINT_TITLE_RES = [
    re.compile(r"^\s*sprint\s*[-–—:]", re.IGNORECASE),
    re.compile(
        r"^\s*sprint\s+\w+\s+\d+\s*[-–—]\s*",
        re.IGNORECASE,
    ),
]

MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_/])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))(?![/])"
)

FENCED_RE = re.compile(r"```[\s\S]*?```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
URL_RE = re.compile(r"https?://[^\s\)>\]]+")
QUOTE_LINE_RE = re.compile(r"(?m)^>.*$")

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9


def canon(login: str | None) -> str | None:
    if not login:
        return None
    return login.lower()


def is_bot(login: str | None) -> bool:
    if not login:
        return True
    n = login.lower()
    return n.endswith("[bot]") or n.endswith("-bot") or n in EXPLICIT_BOTS


def is_non_code(path: str) -> bool:
    p = path.lower()
    if p.startswith("docs/") or "/docs/" in p:
        return True
    if p.endswith(NON_CODE_EXTS):
        return True
    base = path.rsplit("/", 1)[-1]
    if base in LOCKFILES:
        return True
    if p.startswith(".github/workflows/") and (p.endswith(".yml") or p.endswith(".yaml")):
        return True
    return False


def code_ratio(files: list[str] | None) -> float:
    if not files:
        return 0.0
    code = sum(1 for f in files if not is_non_code(f))
    return code / len(files)


def record_display(display: dict[str, str], raw: str | None) -> None:
    c = canon(raw)
    if not c or c in display:
        return
    display[c] = raw


def load_inputs():
    with open(DATA_IN / "prs.json", encoding="utf-8") as f:
        prs = json.load(f)
    with open(DATA_IN / "reviews.json", encoding="utf-8") as f:
        reviews = json.load(f)
    with open(DATA_IN / "comments.json", encoding="utf-8") as f:
        comments = json.load(f)
    with open(DATA_IN / "issues.json", encoding="utf-8") as f:
        issues = json.load(f)
    codeowners_txt = (DATA_IN / "codeowners.txt").read_text(encoding="utf-8")
    with open(DATA_IN / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return prs, reviews, comments, issues, codeowners_txt, meta


def parse_codeowners_spec(text: str) -> GitIgnoreSpec | None:
    globs = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        token = s.split()[0]
        globs.append(token)
    if not globs:
        return None
    return GitIgnoreSpec.from_lines(globs)


def window_bounds(meta: dict):
    ws = meta["window_start"]
    we = meta["window_end"]
    start = datetime.fromisoformat(ws + "T00:00:00+00:00").replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(we + "T23:59:59.999999+00:00").replace(tzinfo=timezone.utc)
    return start, end


def bucket_index(ts: datetime, start: datetime, end: datetime) -> int:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    span = (end - start).total_seconds()
    if span <= 0:
        return 0
    delta = (ts - start).total_seconds()
    delta = max(0.0, min(delta, span))
    b = int(delta / (span / 3.0))
    return min(2, max(0, b))


def parse_ts(s: str) -> datetime:
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s)


def dedupe_reviews(reviews: list, pr_author_by_number: dict[int, str | None]):
    """Return list of kept review dicts: one per (reviewer, pr), best state, earliest time."""
    by_key: dict[tuple[str, int], tuple[int, str, dict]] = {}
    for r in reviews:
        auth = (r.get("author") or {}).get("login")
        if is_bot(auth):
            continue
        st = r.get("state") or ""
        if st == "PENDING":
            continue
        if st not in STATE_PRI:
            continue
        prn = r.get("pullRequestNumber")
        if prn is None:
            continue
        ca = canon(auth)
        if not ca:
            continue
        pa = pr_author_by_number.get(prn)
        if ca == canon(pa):
            continue
        pri = STATE_PRI[st]
        sub = r.get("submittedAt") or ""
        key = (ca, int(prn))
        cur = by_key.get(key)
        if cur is None:
            by_key[key] = (pri, sub, r)
        else:
            cpri, csub, _ = cur
            if pri > cpri or (pri == cpri and sub < csub):
                by_key[key] = (pri, sub, r)
    return [t[2] for t in by_key.values()]


def clean_mention_body(body: str | None) -> str:
    if not body:
        return ""
    t = body
    t = FENCED_RE.sub(" ", t)
    t = INLINE_CODE_RE.sub(" ", t)
    t = HTML_COMMENT_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = QUOTE_LINE_RE.sub(" ", t)
    return t


def sprint_issue_numbers(issues: list) -> set[int]:
    out = set()
    for iss in issues:
        title = iss.get("title") or ""
        if any(rx.search(title) for rx in SPRINT_TITLE_RES):
            out.add(int(iss["number"]))
    return out


def extract_mentions(
    issues: list,
    comments: list,
    sprint_nums: set[int],
    inbound: dict[str, int],
    parents_by: dict[str, list[tuple[int, str]]],
    display: dict[str, str],
):
    for iss in issues:
        num = int(iss["number"])
        if num in sprint_nums:
            continue
        body = clean_mention_body(iss.get("body"))
        raw_author = (iss.get("author") or {}).get("login")
        ac = canon(raw_author)
        for m in MENTION_RE.finditer(body):
            handle = m.group(1)
            hc = canon(handle)
            if not hc or is_bot(handle):
                continue
            if ac and hc == ac:
                continue
            record_display(display, handle)
            inbound[hc] = inbound.get(hc, 0) + 1
            parents_by.setdefault(hc, []).append((num, iss.get("createdAt") or ""))

    for c in comments:
        pn = c.get("parentNumber")
        pk = c.get("parentKind")
        if pk == "issue" and pn is not None and int(pn) in sprint_nums:
            continue
        body = clean_mention_body(c.get("body"))
        raw_author = (c.get("author") or {}).get("login")
        ac = canon(raw_author)
        for m in MENTION_RE.finditer(body):
            handle = m.group(1)
            hc = canon(handle)
            if not hc or is_bot(handle):
                continue
            if ac and hc == ac:
                continue
            record_display(display, handle)
            inbound[hc] = inbound.get(hc, 0) + 1
            created = c.get("createdAt") or ""
            par = int(pn) if pn is not None else -1
            parents_by.setdefault(hc, []).append((par, created))


def is_revert_pr(pr: dict) -> bool:
    title = (pr.get("title") or "").lower()
    if title.startswith("revert "):
        return True
    labels = pr.get("labels") or []
    for lab in labels:
        if "revert" in str(lab).lower():
            return True
    return False


def pr_touches_codeowners(pr: dict, spec: GitIgnoreSpec | None) -> bool:
    if spec is None:
        return False
    files = pr.get("files") or []
    return any(spec.match_file(f) for f in files)


def apply_sieve(
    candidates: list[str],
    stats: dict[str, dict],
    filtered: list[dict],
):
    """Mutates: removes from candidates, appends to filtered. Sieve order: floor, docs_only, burst."""
    remaining = []
    for login in candidates:
        s = stats[login]
        m = s["merged_prs_authored"]
        if m < 5:
            filtered.append(
                {
                    "login": s["display"],
                    "reason": "below_activity_floor",
                    "merged_prs_authored": m,
                    "reviews_given": s["reviews_given"],
                    "comments_authored": s["comments_authored"],
                }
            )
            continue
        prs_a = s["authored_prs"]
        if prs_a and all(code_ratio(p.get("files")) == 0.0 for p in prs_a):
            filtered.append(
                {
                    "login": s["display"],
                    "reason": "docs_only",
                    "merged_prs_authored": m,
                    "reviews_given": s["reviews_given"],
                    "comments_authored": s["comments_authored"],
                }
            )
            continue
        if len(s["active_buckets"]) < 2:
            filtered.append(
                {
                    "login": s["display"],
                    "reason": "single_month_burst",
                    "merged_prs_authored": m,
                    "reviews_given": s["reviews_given"],
                    "comments_authored": s["comments_authored"],
                }
            )
            continue
        remaining.append(login)
    return remaining


def compute_signals(
    pool: list[str],
    stats: dict[str, dict],
    inbound: dict[str, int],
    authors_reviewed_by: dict[str, set[str]],
    co_spec: GitIgnoreSpec | None,
    pr_by_number: dict[int, dict],
    deduped_reviews: list,
):
    rows = []
    reviewer_co_prs: dict[str, set[int]] = defaultdict(set)
    for r in deduped_reviews:
        auth = (r.get("author") or {}).get("login")
        c = canon(auth)
        if not c or c not in pool:
            continue
        prn = int(r["pullRequestNumber"])
        pr = pr_by_number.get(prn)
        if pr and pr_touches_codeowners(pr, co_spec):
            reviewer_co_prs[c].add(prn)

    for login in pool:
        s = stats[login]
        authored = s["authored_prs"]
        lines = 0.0
        reverts = 0
        for pr in authored:
            adds = int(pr.get("additions") or 0)
            dels = int(pr.get("deletions") or 0)
            cr = code_ratio(pr.get("files"))
            non_doc = (adds + dels) * cr
            chunk = min(non_doc, 500.0)
            lines += chunk
            if is_revert_pr(pr):
                reverts += 1
        m = len(authored)
        rr = reverts / m if m else 0.0
        reviewed_set = s["prs_reviewed_set"]
        rows.append(
            {
                "login": login,
                "display": s["display"],
                "lines_shipped": lines,
                "merged_prs_authored": m,
                "revert_rate": rr,
                "prs_reviewed": len(reviewed_set),
                "distinct_authors_reviewed": len(authors_reviewed_by.get(login, set())),
                "inbound_mentions": float(inbound.get(login, 0)),
                "strict_codeowners_touches": len(reviewer_co_prs.get(login, set())),
            }
        )
    return rows


def score_and_rank(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).set_index("login")
    df["revert_rate_inverted"] = 1.0 - df["revert_rate"]
    pct_cols = [
        "lines_shipped",
        "distinct_authors_reviewed",
        "inbound_mentions",
        "strict_codeowners_touches",
        "revert_rate_inverted",
    ]
    for col in pct_cols:
        df[f"{col}_pct"] = df[col].rank(method="average", pct=True)
    df["score"] = sum(df[f"{k}_pct"] * w for k, w in WEIGHTS.items())
    df = df.sort_values(
        by=["score", "inbound_mentions", "distinct_authors_reviewed", "display"],
        ascending=[False, False, False, True],
    )
    return df


def gather_evidence(
    login: str,
    stats: dict[str, dict],
    mention_parents_by: dict[str, list[tuple[int, str]]],
    pr_by_number: dict[int, dict],
) -> dict:
    authored = stats[login]["authored_prs"]

    def pr_contrib(pr):
        adds = int(pr.get("additions") or 0)
        dels = int(pr.get("deletions") or 0)
        cr = code_ratio(pr.get("files"))
        return min((adds + dels) * cr, 500.0)

    top_auth = sorted(authored, key=lambda p: (-pr_contrib(p), -int(p.get("number") or 0)))[:3]
    top_auth_nums = [int(p["number"]) for p in top_auth]

    reviewed_nums = list(stats[login]["prs_reviewed_set"])

    def merged_ts(prn: int) -> str:
        pr = pr_by_number.get(prn) or {}
        return pr.get("mergedAt") or ""

    top_rev = sorted(reviewed_nums, key=lambda n: merged_ts(n), reverse=True)[:3]

    raw_parents = mention_parents_by.get(login, [])
    seen_p = []
    seen_set = set()
    for par, created in sorted(raw_parents, key=lambda x: x[1], reverse=True):
        if par in seen_set or par < 0:
            continue
        seen_set.add(par)
        seen_p.append(par)
        if len(seen_p) >= 3:
            break

    return {
        "top_authored_pr_numbers": top_auth_nums,
        "top_reviewed_pr_numbers": top_rev,
        "sample_mention_parents": seen_p,
    }


def write_outputs(candidates_out: list, filtered_out: list, meta_out: dict):
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    with open(DATA_OUT / "candidates.json", "w", encoding="utf-8") as f:
        json.dump(candidates_out, f, indent=2)
    with open(DATA_OUT / "filtered.json", "w", encoding="utf-8") as f:
        json.dump(filtered_out, f, indent=2)
    with open(DATA_OUT / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)


def bot_check_top_authors(prs: list, display: dict[str, str], n: int = 15) -> list[tuple[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    for pr in prs:
        auth = (pr.get("author") or {}).get("login")
        if is_bot(auth):
            continue
        c = canon(auth)
        if not c:
            continue
        record_display(display, auth)
        counts[c] += 1
    order = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return [(display[k], v) for k, v in order[:n]]


def main():
    prs, reviews, comments, issues, codeowners_txt, meta = load_inputs()
    co_spec = parse_codeowners_spec(codeowners_txt)
    start, end = window_bounds(meta)
    display: dict[str, str] = {}

    pr_by_number: dict[int, dict] = {int(p["number"]): p for p in prs}
    pr_author_by_number: dict[int, str | None] = {
        int(p["number"]): (p.get("author") or {}).get("login") for p in prs
    }

    for pr in sorted(prs, key=lambda p: int(p["number"])):
        auth = (pr.get("author") or {}).get("login")
        record_display(display, auth)

    deduped = dedupe_reviews(reviews, pr_author_by_number)

    for r in deduped:
        record_display(display, (r.get("author") or {}).get("login"))

    for c in comments:
        record_display(display, (c.get("author") or {}).get("login"))

    for iss in issues:
        record_display(display, (iss.get("author") or {}).get("login"))

    prs_reviewed_by: dict[str, set[int]] = defaultdict(set)
    authors_reviewed_by: dict[str, set[str]] = defaultdict(set)
    for r in deduped:
        rev = (r.get("author") or {}).get("login")
        rc = canon(rev)
        if not rc:
            continue
        prn = int(r["pullRequestNumber"])
        prs_reviewed_by[rc].add(prn)
        pa = pr_author_by_number.get(prn)
        if pa and not is_bot(pa) and canon(pa):
            authors_reviewed_by[rc].add(canon(pa))

    sprint_nums = sprint_issue_numbers(issues)
    inbound: dict[str, int] = defaultdict(int)
    mention_parents_by: dict[str, list[tuple[int, str]]] = defaultdict(list)
    extract_mentions(issues, comments, sprint_nums, inbound, mention_parents_by, display)

    candidate_set: set[str] = set()
    for pr in prs:
        auth = (pr.get("author") or {}).get("login")
        c = canon(auth)
        if c and not is_bot(auth):
            candidate_set.add(c)
    for rc in prs_reviewed_by:
        if not is_bot(rc):
            candidate_set.add(rc)
    for c in comments:
        auth = (c.get("author") or {}).get("login")
        cc = canon(auth)
        if cc and not is_bot(auth):
            candidate_set.add(cc)

    candidates_seen = len(candidate_set)
    stats: dict[str, dict] = {}
    for c in candidate_set:
        stats[c] = {
            "display": display.get(c, c),
            "merged_prs_authored": 0,
            "authored_prs": [],
            "reviews_given": 0,
            "comments_authored": 0,
            "prs_reviewed_set": set(),
            "active_buckets": set(),
        }

    for pr in prs:
        auth = (pr.get("author") or {}).get("login")
        c = canon(auth)
        if not c or c not in stats or is_bot(auth):
            continue
        stats[c]["merged_prs_authored"] += 1
        stats[c]["authored_prs"].append(pr)
        mt = pr.get("mergedAt")
        if mt:
            stats[c]["active_buckets"].add(bucket_index(parse_ts(mt), start, end))

    for r in deduped:
        auth = (r.get("author") or {}).get("login")
        rc = canon(auth)
        if not rc or rc not in stats:
            continue
        st = r.get("submittedAt")
        if st:
            stats[rc]["active_buckets"].add(bucket_index(parse_ts(st), start, end))

    for c in comments:
        auth = (c.get("author") or {}).get("login")
        cc = canon(auth)
        if not cc or cc not in stats or is_bot(auth):
            continue
        stats[cc]["comments_authored"] += 1
        ct = c.get("createdAt")
        if ct:
            stats[cc]["active_buckets"].add(bucket_index(parse_ts(ct), start, end))

    for c in candidate_set:
        stats[c]["reviews_given"] = len(prs_reviewed_by.get(c, set()))
        stats[c]["prs_reviewed_set"] = set(prs_reviewed_by.get(c, set()))

    filtered_list: list[dict] = []
    sieve_order = sorted(candidate_set)
    surviving = apply_sieve(sieve_order, stats, filtered_list)

    if len(surviving) < 5:
        raise RuntimeError(f"Pool size {len(surviving)} < 5 after sieve")

    rows = compute_signals(
        surviving,
        stats,
        dict(inbound),
        authors_reviewed_by,
        co_spec,
        pr_by_number,
        deduped,
    )
    df = score_and_rank(rows)

    dist = df["score"]
    score_distribution = {
        "min": float(dist.min()),
        "p25": float(dist.quantile(0.25)),
        "median": float(dist.median()),
        "p75": float(dist.quantile(0.75)),
        "p90": float(dist.quantile(0.90)),
        "max": float(dist.max()),
    }

    filtered_counts: dict[str, int] = defaultdict(int)
    for f in filtered_list:
        filtered_counts[f["reason"]] += 1

    meta_notes = [
        "Bots filtered by [bot] suffix, -bot suffix, or explicit list (incl. 'claude' as automation).",
        "Reviews deduped per (reviewer, PR), state priority CHANGES_REQUESTED>APPROVED>COMMENTED.",
        "Sprint-issue mentions excluded.",
        "Glob matching via pathspec.GitIgnoreSpec — close approximation of CODEOWNERS.",
        "lines_shipped uses code_ratio = code_files/total_files, capped at 500 per PR.",
        "Comments capped at 30k by GitHub REST pagination (most recent in window). Mention counts may undersample older window days uniformly; percentile ranks remain robust.",
        "Reviews and files inline-truncated at 50/100 per PR in Phase 1; rare large PRs partially counted.",
        "Inline PR review comments (/pulls/comments) not pulled in Phase 1 — top-level comments power mentions.",
    ]

    meta_out = {
        "scored_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "window_start": meta["window_start"],
        "window_end": meta["window_end"],
        "pool_size": len(surviving),
        "candidates_seen_pre_sieve": candidates_seen,
        "filtered_counts": dict(filtered_counts),
        "score_distribution": score_distribution,
        "weights": WEIGHTS,
        "notes": meta_notes,
    }

    candidates_out = []
    rank = 1
    for login, row in df.iterrows():
        login_s = str(login)
        evid = gather_evidence(login_s, stats, mention_parents_by, pr_by_number)
        candidates_out.append(
            {
                "login": row["display"],
                "rank": rank,
                "score": round(float(row["score"]), 3),
                "signals": {
                    "lines_shipped": float(row["lines_shipped"]),
                    "merged_prs_authored": int(row["merged_prs_authored"]),
                    "revert_rate": float(row["revert_rate"]),
                    "prs_reviewed": int(row["prs_reviewed"]),
                    "distinct_authors_reviewed": int(row["distinct_authors_reviewed"]),
                    "inbound_mentions": float(row["inbound_mentions"]),
                    "strict_codeowners_touches": int(row["strict_codeowners_touches"]),
                },
                "percentiles": {
                    "lines_shipped": round(float(row["lines_shipped_pct"]), 3),
                    "revert_rate_inverted": round(float(row["revert_rate_inverted_pct"]), 3),
                    "distinct_authors_reviewed": round(
                        float(row["distinct_authors_reviewed_pct"]),
                        3,
                    ),
                    "inbound_mentions": round(float(row["inbound_mentions_pct"]), 3),
                    "strict_codeowners_touches": round(
                        float(row["strict_codeowners_touches_pct"]),
                        3,
                    ),
                },
                "evidence": evid,
            }
        )
        rank += 1

    write_outputs(candidates_out, filtered_list, meta_out)

    bot_rows = bot_check_top_authors(prs, display)
    ws = meta["window_start"]
    we = meta["window_end"]
    print(f"Phase 2 complete  (window: {ws} → {we})\n")
    print("[bot-check] Top 15 authors by merged PRs (post-bot-filter):")
    for name, cnt in bot_rows:
        print(f"  {name:<20} {cnt}")
    print()
    fc = meta_out["filtered_counts"]
    print(
        f"Pre-sieve candidates: {candidates_seen} → Pool: {len(surviving)}\n"
        f"Drops: below_activity={fc.get('below_activity_floor', 0)}, "
        f"docs_only={fc.get('docs_only', 0)}, "
        f"single_month_burst={fc.get('single_month_burst', 0)}\n"
    )
    print("Top 5:")
    for c in candidates_out[:5]:
        sig = c["signals"]
        print(
            f"  {c['rank']}. {c['login']:<8} {c['score']:.3f}  {sig['merged_prs_authored']} merged  "
            f"{sig['distinct_authors_reviewed']} reviewed-authors  {int(sig['inbound_mentions'])} mentions  "
            f"{sig['strict_codeowners_touches']} strict"
        )
    print("\nWrote candidates.json, filtered.json, meta.json")


if __name__ == "__main__":
    main()
