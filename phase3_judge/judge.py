"""
Phase 3: LLM judge — pattern label + narrative for top candidates (annotation only).

One Gemini request batches all top-10 profiles (retries only on parse/hype issues).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_PATH = ROOT / "phase2_score" / "data" / "candidates.json"
PRS_PATH = ROOT / "phase1_pull" / "data" / "prs.json"
META_PATH = ROOT / "phase2_score" / "data" / "meta.json"
OUTPUT_PATH = ROOT / "phase3_judge" / "data" / "annotations.json"

MODEL = "gemini-2.5-flash"

PATTERN_ENUM = frozenset(
    {
        "broad_high_leverage",
        "shipper_specialist",
        "reviewer_specialist",
        "domain_owner",
        "infrastructure_steward",
        "security_steward",
        "other",
    }
)

BANNED_SUBSTRINGS = (
    "amazing",
    "rockstar",
    "10x",
    "incredible",
    "outstanding",
    "superstar",
    "genius",
    "crushing it",
)

log = logging.getLogger(__name__)


def _load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _pr_lookup(prs: list) -> dict[int, str]:
    out: dict[int, str] = {}
    for row in prs:
        num = row.get("number")
        title = row.get("title")
        if isinstance(num, int) and isinstance(title, str):
            out[num] = title
    return out


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_llm_value(text: str):
    try:
        return json.loads(_strip_json_fence(text))
    except json.JSONDecodeError:
        return None


def _coerce_batch_list(parsed) -> list | None:
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("annotations", "results", "judgments", "items"):
            v = parsed.get(key)
            if isinstance(v, list):
                return v
    return None


def _contains_banned(summary: str) -> bool:
    low = summary.lower()
    for b in BANNED_SUBSTRINGS:
        if b in low:
            return True
    return False


def _normalize_pattern(raw: str | None) -> str:
    if raw is None:
        return "other"
    p = str(raw).strip()
    return p if p in PATTERN_ENUM else "other"


def _summary_has_evidence_anchor(
    summary: str,
    authored_nums: list[int],
    reviewed_nums: list[int],
    authored_titles: list[str],
    reviewed_titles: list[str],
) -> bool:
    for n in authored_nums + reviewed_nums:
        if f"#{n}" in summary:
            return True
        if re.search(rf"\b{n}\b", summary):
            return True
    s_low = summary.lower()
    for t in authored_titles + reviewed_titles:
        if not t or t.startswith("(title not in"):
            continue
        tl = t.lower()
        if len(tl) >= 10 and tl in s_low:
            return True
        frag = tl[:40].strip()
        if len(frag) >= 12 and frag in s_low:
            return True
    return False


def _deterministic_summary(login: str, rank: int, merged: int, reviewed: int) -> str:
    return f"{login} ranks #{rank} with {merged} merged PRs and {reviewed} reviews."


def _candidate_section(
    *,
    login: str,
    rank: int,
    pool_size: int,
    score: float,
    signals: dict,
    authored_nums: list[int],
    authored_titles: list[str],
    reviewed_nums: list[int],
    reviewed_titles: list[str],
    mention_parents: list[int],
) -> str:
    merged = signals["merged_prs_authored"]
    lines_shipped = signals["lines_shipped"]
    distinct_auth = signals["distinct_authors_reviewed"]
    prs_rev = signals["prs_reviewed"]
    mentions = signals["inbound_mentions"]
    codeowners = signals["strict_codeowners_touches"]
    revert_rate = signals["revert_rate"]

    def pr_lines(nums: list[int], titles: list[str]) -> str:
        lines = []
        for n, tit in zip(nums, titles, strict=False):
            lines.append(f"- #{n}: {tit}")
        return "\n".join(lines)

    mention_line = ", ".join(f"#{n}" for n in mention_parents) if mention_parents else "(none)"

    return f"""### Candidate: {login}
Engineer: {login}
Rank: {rank}/{pool_size} (composite score: {score:.3f})

Signals (raw counts):
- Merged PRs authored: {merged}
- Lines shipped (code-weighted, capped per PR): {lines_shipped:.0f}
- Distinct authors reviewed: {distinct_auth}
- PRs reviewed: {prs_rev}
- Inbound @-mentions: {mentions}
- Strict CODEOWNERS path touches (high-risk reviews): {codeowners}
- Revert rate: {revert_rate:.3f}

Recent shipping work (PR titles):
{pr_lines(authored_nums, authored_titles)}

Recent reviewing work (PR titles):
{pr_lines(reviewed_nums, reviewed_titles)}

Sample @-mention parent PR numbers (context only; titles may be outside the window): {mention_line}

Tasks for this candidate:
1. Pick ONE pattern label from this exact list: broad_high_leverage, shipper_specialist, reviewer_specialist, domain_owner, infrastructure_steward, security_steward, other
2. Write a 2-3 sentence summary in plain prose. Reference at least one real PR title from above. No hype words ("amazing", "rockstar", "10x", "incredible", "outstanding"). No emoji.
3. Confidence: high if the pattern is unambiguous, medium if mixed, low if data is sparse.
"""


def _build_batch_prompt(
    sections: list[str],
    *,
    strict_retry: bool,
    hype_retry: bool,
) -> str:
    body = "\n\n---\n\n".join(sections)
    strict = ""
    if strict_retry:
        strict = (
            "\n\nIMPORTANT: Respond with ONLY a JSON array. "
            "No markdown, no code fences, no text before or after the JSON.\n"
        )
    hype = ""
    if hype_retry:
        hype = (
            "\n\nDo not use hype or superlatives (e.g. amazing, rockstar, 10x, "
            "incredible, outstanding, superstar, genius, crushing it). "
            "Use neutral professional tone for every summary.\n"
        )
    return f"""You are summarizing software engineers' GitHub impact at PostHog over the last 90 days.

There are exactly {len(sections)} engineers below, in descending impact rank (best first).

{body}

Return a JSON array of exactly {len(sections)} objects, in the SAME ORDER as the candidates above (first object = highest rank). Each object must include:
- "login": must match the Engineer login for that block
- "pattern": one of broad_high_leverage, shipper_specialist, reviewer_specialist, domain_owner, infrastructure_steward, security_steward, other
- "summary": 2-3 sentences, referencing at least one supplied PR title
- "confidence": high | medium | low

Example shape (structure only): [{{"login":"...","pattern":"...","summary":"...","confidence":"high"}}, ...]
{strict}{hype}"""


def _generate_json(client: genai.Client, prompt: str) -> str:
    cfg = types.GenerateContentConfig(response_mime_type="application/json")
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=cfg,
    )
    if not resp.text:
        return ""
    return resp.text.strip()


def _finalize_row(
    data: dict | None,
    login: str,
    rank: int,
    merged: int,
    reviewed: int,
) -> tuple[str, str, str]:
    if not isinstance(data, dict):
        return "other", "(LLM output unparseable)", "low"
    pattern = _normalize_pattern(data.get("pattern"))
    summary = data.get("summary")
    confidence = data.get("confidence")
    if not isinstance(summary, str) or not summary.strip():
        summary = _deterministic_summary(login, rank, merged, reviewed)
        confidence = "low"
    else:
        summary = summary.strip()
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"
    return pattern, summary, confidence


def _prepare_row(
    cand: dict,
    pr_titles: dict[int, str],
    pool_size: int,
) -> dict:
    login = cand["login"]
    rank = int(cand["rank"])
    score = float(cand["score"])
    signals = cand["signals"]
    ev = cand.get("evidence") or {}
    authored_nums = list(ev.get("top_authored_pr_numbers") or [])[:3]
    reviewed_nums = list(ev.get("top_reviewed_pr_numbers") or [])[:3]
    mention_parents = list(ev.get("sample_mention_parents") or [])[:3]
    authored_titles = [pr_titles.get(n, "(title not in pull data)") for n in authored_nums]
    reviewed_titles = [pr_titles.get(n, "(title not in pull data)") for n in reviewed_nums]
    merged = int(signals["merged_prs_authored"])
    reviewed = int(signals["prs_reviewed"])
    section = _candidate_section(
        login=login,
        rank=rank,
        pool_size=pool_size,
        score=score,
        signals=signals,
        authored_nums=authored_nums,
        authored_titles=authored_titles,
        reviewed_nums=reviewed_nums,
        reviewed_titles=reviewed_titles,
        mention_parents=mention_parents,
    )
    return {
        "login": login,
        "rank": rank,
        "score": score,
        "signals": signals,
        "merged": merged,
        "reviewed": reviewed,
        "authored_nums": authored_nums,
        "reviewed_nums": reviewed_nums,
        "authored_titles": authored_titles,
        "reviewed_titles": reviewed_titles,
        "section": section,
    }


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is not set. Export your Gemini API key and re-run:\n"
            "  export GEMINI_API_KEY=...\n"
            "  uv run phase3_judge/judge.py"
        )

    t0 = time.perf_counter()
    candidates = _load_json(CANDIDATES_PATH)
    sorted_cands = sorted(candidates, key=lambda c: int(c["rank"]))
    top = sorted_cands[:10]

    meta = _load_json(META_PATH)
    pool_size = int(meta.get("pool_size", len(sorted_cands)))

    pr_rows = _load_json(PRS_PATH)
    lookup = _pr_lookup(pr_rows)

    print("[setup] Top 10 from candidates.json")

    prepared = [_prepare_row(c, lookup, pool_size) for c in top]
    sections = [r["section"] for r in prepared]

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def run_batch(strict: bool, hype: bool) -> list | None:
        prompt = _build_batch_prompt(sections, strict_retry=strict, hype_retry=hype)
        raw = _generate_json(client, prompt)
        parsed = _parse_llm_value(raw)
        return _coerce_batch_list(parsed)

    llm_rows = run_batch(strict=False, hype=False)
    if llm_rows is None:
        llm_rows = run_batch(strict=True, hype=False)

    llm_by_login: dict[str, dict] = {}
    if isinstance(llm_rows, list):
        for item in llm_rows:
            if isinstance(item, dict) and isinstance(item.get("login"), str):
                llm_by_login[item["login"]] = item

    annotations: list[dict] = []
    any_banned = False

    for r in prepared:
        login = r["login"]
        rank = r["rank"]
        merged = r["merged"]
        reviewed = r["reviewed"]
        llm = llm_by_login.get(login)
        pattern, summary, confidence = _finalize_row(llm, login, rank, merged, reviewed)
        if _contains_banned(summary):
            any_banned = True
        annotations.append(
            {
                "_pattern": pattern,
                "_summary": summary,
                "_confidence": confidence,
                "_r": r,
            }
        )

    if any_banned:
        llm_rows2 = run_batch(strict=False, hype=True)
        if isinstance(llm_rows2, list):
            llm_by_login = {}
            for item in llm_rows2:
                if isinstance(item, dict) and isinstance(item.get("login"), str):
                    llm_by_login[item["login"]] = item
            for ann in annotations:
                r = ann["_r"]
                login = r["login"]
                llm = llm_by_login.get(login)
                p2, s2, c2 = _finalize_row(llm, login, r["rank"], r["merged"], r["reviewed"])
                ann["_pattern"] = p2
                ann["_summary"] = s2
                ann["_confidence"] = c2

        for ann in annotations:
            r = ann["_r"]
            if _contains_banned(ann["_summary"]):
                ann["_summary"] = _deterministic_summary(
                    r["login"], r["rank"], r["merged"], r["reviewed"]
                )
                ann["_confidence"] = "low"

    out: list[dict] = []
    for ann in annotations:
        r = ann["_r"]
        summary = ann["_summary"]
        if not _summary_has_evidence_anchor(
            summary,
            r["authored_nums"],
            r["reviewed_nums"],
            r["authored_titles"],
            r["reviewed_titles"],
        ):
            log.warning(
                "[%s] summary may lack PR anchor from evidence (rank=%s)",
                r["login"],
                r["rank"],
            )
        out.append(
            {
                "login": r["login"],
                "rank": r["rank"],
                "score": r["score"],
                "pattern": ann["_pattern"],
                "summary": summary,
                "confidence": ann["_confidence"],
                "evidence": {
                    "top_authored_pr_numbers": r["authored_nums"],
                    "top_authored_pr_titles": r["authored_titles"],
                    "top_reviewed_pr_numbers": r["reviewed_nums"],
                    "top_reviewed_pr_titles": r["reviewed_titles"],
                },
            }
        )

    for row in out:
        login = row["login"]
        pat = row["pattern"]
        conf = row["confidence"]
        print(f"[judge] {login:<22} → {pat:<26} ({conf})")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    elapsed = time.perf_counter() - t0
    print()
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)} ({len(out)} entries)")
    print(f"elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
