"""
Score, dedup, and categorise raw candidates into ``data/candidates.csv``.

Reads the raw candidates produced by ``discover.py`` (``raw_candidates.json``) and, for each one:

1. HARD dedup  -- exact normalised-domain OR normalised-name match against companies + candidates
   already on file. Matches are skipped entirely (already known / recorded).
2. SOFT dedup  -- local sentence-transformer embedding of ``name + " " + one_line`` compared (cosine)
   against existing companies (``Company + " " + Focus``) and existing candidates. If similarity
   exceeds ``SOFT_DUP_THRESHOLD`` the row is *recorded* but marked ``rejected`` as a likely duplicate.
3. Claude scoring -- structured JSON: is_geospatial + confidence, best category (one of the 7), focus
   blurb, best-effort office_size/country/city/address, sustainability_score, quality_score, reasoning.
4. Bucketing -- not-geospatial / low-confidence -> ``rejected`` (recorded); otherwise ``pending`` for
   owner review. Nothing is ever auto-accepted.

Scored rows are mapped into the exact ``common.CANDIDATE_COLUMNS`` schema and appended to
``data/candidates.csv``.

Run:
    python scripts/score.py [--in raw_candidates.json] [--model ...]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import common  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_MODEL = os.environ.get("SCORE_MODEL", "claude-sonnet-4-6")
CHEAP_MODEL = "claude-haiku-4-5"

# Shared hand-off file from discover.py.
DEFAULT_IN = os.path.join(common.REPO_ROOT, "raw_candidates.json")

# Soft-dedup cosine threshold (above => likely duplicate).
SOFT_DUP_THRESHOLD = 0.85

# Below this geo confidence we treat the candidate as not-geospatial and reject it.
GEO_CONFIDENCE_FLOOR = 0.5

# Quality-score policy (owner-defined): auto-accept at/above ACCEPT, auto-reject below REJECT, and send
# the band in between to manual review. Rejected rows are still recorded (dedup memory + eyeballing).
AUTO_ACCEPT_QUALITY = 0.9
AUTO_REJECT_QUALITY = 0.7

MAX_TOKENS = 1024

# Name of the custom tool we force the model to call for structured scoring output.
SCORE_TOOL_NAME = "record_company_score"

VALID_OFFICE_SIZES = {"S", "M", "L"}


# ---------------------------------------------------------------------------
# Structured-output tool schema
# ---------------------------------------------------------------------------
def _score_tool() -> Dict[str, Any]:
    """Custom client-tool definition used with ``tool_choice`` to force structured JSON output."""
    return {
        "name": SCORE_TOOL_NAME,
        "description": "Record the structured assessment of a candidate geospatial company.",
        "input_schema": {
            "type": "object",
            "properties": {
                "is_geospatial": {
                    "type": "boolean",
                    "description": "True if this is genuinely a geospatial / Earth-observation / GIS company.",
                },
                "confidence": {
                    "type": "number",
                    "description": "Confidence 0-1 that the company is geospatial.",
                },
                "entity_type": {
                    "type": "string",
                    "enum": ["company", "public_sector", "research", "other"],
                    "description": "company = commercial firm; public_sector = mapping/space agency or "
                    "significant public body; research = university/institute; other = anything else. "
                    "company, public_sector and research are all wanted; 'other' is not.",
                },
                "category": {
                    "type": "string",
                    "enum": list(common.CATEGORIES),
                    "description": "Best-fitting category.",
                },
                "focus": {"type": "string", "description": "Short focus blurb (what they do)."},
                "office_size": {
                    "type": "string",
                    "enum": ["S", "M", "L", ""],
                    "description": "Best-effort company/office size: S, M, L, or empty if unknown.",
                },
                "country": {"type": "string"},
                "city": {"type": "string"},
                "address": {"type": "string"},
                "sustainability_score": {
                    "type": "number",
                    "description": "0-1: how sustainability / climate / agritech focused.",
                },
                "quality_score": {
                    "type": "number",
                    "description": "0-1: overall fit/notability for an awesome-list.",
                },
                "reasoning": {"type": "string", "description": "One or two sentences explaining the call."},
            },
            "required": ["is_geospatial", "entity_type", "confidence", "category", "focus", "reasoning"],
        },
    }


# ---------------------------------------------------------------------------
# Dedup helpers
# ---------------------------------------------------------------------------
def _existing_corpus(companies: pd.DataFrame, candidates: pd.DataFrame) -> tuple[List[str], List[str]]:
    """Return parallel lists of (label, text) for every existing company + candidate, for soft dedup."""
    labels: List[str] = []
    texts: List[str] = []
    if companies is not None and not companies.empty:
        for name, focus in zip(companies.get("Company", []), companies.get("Focus", [])):
            labels.append(str(name or "").strip() or "?")
            texts.append(f"{name or ''} {focus or ''}".strip())
    if candidates is not None and not candidates.empty:
        for name, focus in zip(candidates.get("Company", []), candidates.get("ProposedFocus", [])):
            labels.append(str(name or "").strip() or "?")
            texts.append(f"{name or ''} {focus or ''}".strip())
    return labels, texts


# ---------------------------------------------------------------------------
# Claude scoring
# ---------------------------------------------------------------------------
def _score_prompt(cand: Dict[str, str]) -> str:
    return (
        "Assess the following organisation for an 'awesome geospatial' list of potential employers & "
        "industry hotspots (commercial companies, plus notable research institutes and public-sector "
        "bodies). Use only the information given (do not search). Be conservative:\n"
        "- If it is not clearly a geospatial / Earth-observation / GIS / mapping / aerial / satellite / "
        "digital-farming organisation, set is_geospatial=false with low confidence.\n"
        "- Set entity_type: 'public_sector' for mapping/space agencies or significant public bodies, "
        "'research' for universities / research institutes, 'company' for commercial firms, else 'other'. "
        "Score a generic local council that merely uses GIS low on quality_score.\n\n"
        f"Name: {cand.get('name', '')}\n"
        f"Website: {cand.get('website', '')}\n"
        f"Description: {cand.get('one_line', '')}\n"
        f"Why new: {cand.get('why_new', '')}\n"
        f"Source: {cand.get('source_url', '')}\n\n"
        f"Call the {SCORE_TOOL_NAME} tool with your structured assessment."
    )


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def call_claude_score(cand: Dict[str, str], model: str) -> Optional[Dict[str, Any]]:
    """Score a single candidate via a forced tool call; return the tool input dict or None on failure.

    ``anthropic`` is imported lazily so this module compiles without the SDK installed.
    """
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    try:
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            tools=[_score_tool()],
            tool_choice={"type": "tool", "name": SCORE_TOOL_NAME},
            messages=[{"role": "user", "content": _score_prompt(cand)}],
        )
    except Exception as exc:  # network / API errors: skip this candidate, don't crash the batch
        print(f"⚠ scoring API call failed for {cand.get('name')!r}: {exc}", file=sys.stderr)
        return None

    for block in getattr(response, "content", []) or []:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", "") == SCORE_TOOL_NAME:
            data = getattr(block, "input", None)
            if isinstance(data, dict):
                return data
    print(f"⚠ no structured tool_use returned for {cand.get('name')!r}", file=sys.stderr)
    return None


# ---------------------------------------------------------------------------
# Row construction
# ---------------------------------------------------------------------------
def _empty_row(cand: Dict[str, str], today: str) -> Dict[str, str]:
    """A candidate row pre-filled with the fields we already know, blanks elsewhere."""
    website = cand.get("website", "")
    row = {col: "" for col in common.CANDIDATE_COLUMNS}
    row.update(
        {
            "Company": cand.get("name", ""),
            "Website": website,
            "Domain": common.normalize_domain(website),
            "DiscoveredDate": today,
            "Source": cand.get("source_url", ""),
            "Status": common.STATUS_PENDING,
        }
    )
    return row


def _apply_score(row: Dict[str, str], scored: Dict[str, Any]) -> Dict[str, str]:
    """Merge a model scoring dict into a candidate row, validating/clamping fields."""
    category = str(scored.get("category", "") or "").strip()
    if category not in common.CATEGORIES:
        category = ""  # unknown/invalid category -> leave blank for owner

    office = str(scored.get("office_size", "") or "").strip().upper()[:1]
    if office not in VALID_OFFICE_SIZES:
        office = ""

    confidence = _coerce_float(scored.get("confidence"))
    quality = _coerce_float(scored.get("quality_score"))
    is_geo = bool(scored.get("is_geospatial"))
    entity_type = str(scored.get("entity_type", "company") or "company").strip().lower()
    reasoning = str(scored.get("reasoning", "") or "").strip()

    row.update(
        {
            "ProposedCategory": category,
            "ProposedFocus": str(scored.get("focus", "") or "").strip(),
            "ProposedCountry": str(scored.get("country", "") or "").strip(),
            "ProposedCity": str(scored.get("city", "") or "").strip(),
            "ProposedAddress": str(scored.get("address", "") or "").strip(),
            "ProposedOfficeSize": office,
            "EntityType": entity_type,
            "GeoConfidence": f"{confidence:.2f}",
            "SustainabilityScore": f"{_coerce_float(scored.get('sustainability_score')):.2f}",
            "QualityScore": f"{_coerce_float(scored.get('quality_score')):.2f}",
            "Reasoning": reasoning,
        }
    )

    # The list now includes companies, research institutes and public-sector bodies — only "other"
    # (and non-geospatial / low-quality) entities are rejected.
    if entity_type not in (common.TYPE_COMPANY, common.TYPE_RESEARCH, common.TYPE_PUBLIC):
        status, note = common.STATUS_REJECTED, f"Rejected: not a relevant entity ({entity_type})"
    elif (not is_geo) or confidence < GEO_CONFIDENCE_FLOOR:
        status, note = common.STATUS_REJECTED, "Rejected: not clearly geospatial (confidence %.2f)" % confidence
    elif quality >= AUTO_ACCEPT_QUALITY:
        status, note = common.STATUS_ACCEPTED, "Auto-accepted: quality %.2f" % quality
    elif quality < AUTO_REJECT_QUALITY:
        status, note = common.STATUS_REJECTED, "Rejected: quality %.2f below bar" % quality
    else:
        status, note = common.STATUS_PENDING, "Pending review: quality %.2f" % quality

    row["Status"] = status
    row["Reasoning"] = f"{reasoning} | {note}".strip(" |") if reasoning else note
    return row


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def score(in_path: str = DEFAULT_IN, model: str = DEFAULT_MODEL) -> pd.DataFrame:
    """Score the raw candidates in ``in_path`` and append the resulting rows to candidates.csv.

    Returns the DataFrame of newly-added rows.
    """
    today = datetime.date.today().isoformat()

    if not os.path.exists(in_path):
        print(f"No raw candidates file at {in_path}; nothing to score.", file=sys.stderr)
        return pd.DataFrame(columns=common.CANDIDATE_COLUMNS)

    try:
        with open(in_path, encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"⚠ could not read raw candidates: {exc}", file=sys.stderr)
        return pd.DataFrame(columns=common.CANDIDATE_COLUMNS)

    if not isinstance(raw, list):
        print("⚠ raw candidates file is not a JSON list.", file=sys.stderr)
        return pd.DataFrame(columns=common.CANDIDATE_COLUMNS)

    companies = common.load_companies()
    candidates = common.load_candidates()
    known_domains, known_names = common.known_keys(companies, candidates)

    # Pre-compute embeddings of the existing corpus once (lazy, only if we have something to compare).
    labels, texts = _existing_corpus(companies, candidates)
    corpus_matrix = common.embed(texts) if texts else None

    new_rows: List[Dict[str, str]] = []
    # In-batch dedup so duplicates *within* this run also collapse.
    batch_domains: set = set()
    batch_names: set = set()

    for item in raw:
        if not isinstance(item, dict):
            print(f"⚠ skipping non-object raw entry: {item!r}", file=sys.stderr)
            continue
        name = str(item.get("name", "") or "").strip()
        if not name:
            print("⚠ skipping raw entry with no name", file=sys.stderr)
            continue

        website = str(item.get("website", "") or "").strip()
        domain = common.normalize_domain(website)
        name_key = common.normalize_name(name)

        # 1. HARD dedup against everything already on file (and earlier in this batch).
        if (domain and (domain in known_domains or domain in batch_domains)) or (
            name_key and (name_key in known_names or name_key in batch_names)
        ):
            print(f"  - hard-dup, skipping: {name!r}")
            continue

        row = _empty_row(item, today)

        # 2. SOFT dedup via embeddings.
        soft_dup_label: Optional[str] = None
        soft_dup_score = 0.0
        if corpus_matrix is not None and len(corpus_matrix) > 0:
            text = f"{name} {item.get('one_line', '') or ''}".strip()
            qvec = common.embed([text])[0]
            soft_dup_score, idx = common.max_cosine_similarity(qvec, corpus_matrix)
            if soft_dup_score > SOFT_DUP_THRESHOLD and idx is not None:
                soft_dup_label = labels[idx]

        if soft_dup_label is not None:
            row["Status"] = common.STATUS_REJECTED
            row["Reasoning"] = f"Likely duplicate of {soft_dup_label} (cosine {soft_dup_score:.2f})"
            row["GeoConfidence"] = ""
            new_rows.append(row)
            if domain:
                batch_domains.add(domain)
            if name_key:
                batch_names.add(name_key)
            print(f"  - soft-dup ({soft_dup_score:.2f} ~ {soft_dup_label!r}), recorded as rejected: {name!r}")
            continue

        # 3. Claude scoring (structured).
        scored = call_claude_score(item, model=model)
        if scored is None:
            # Could not score: record as pending with a note so it isn't silently lost.
            row["Reasoning"] = "Scoring unavailable; needs manual review."
            row["Status"] = common.STATUS_PENDING
        else:
            row = _apply_score(row, scored)

        new_rows.append(row)
        if domain:
            batch_domains.add(domain)
        if name_key:
            batch_names.add(name_key)
        print(f"  + scored {name!r} -> {row['Status']} ({row.get('ProposedCategory') or 'no category'})")

    new_df = pd.DataFrame(new_rows, columns=common.CANDIDATE_COLUMNS)
    if new_df.empty:
        print("No new candidate rows to append.")
        return new_df

    # 4. Append to candidates.csv (load existing, concat, save once).
    combined = pd.concat([candidates, new_df], ignore_index=True)
    common.save_candidates(combined)
    print(f"Appended {len(new_df)} rows to {common.CANDIDATES_CSV} (now {len(combined)} total).")
    return new_df


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Score + dedup raw candidates into candidates.csv.")
    parser.add_argument("--in", dest="in_path", default=DEFAULT_IN, help="Raw candidates JSON (from discover.py).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Anthropic model id (cheap: {CHEAP_MODEL}).")
    args = parser.parse_args(argv)
    score(in_path=args.in_path, model=args.model)


if __name__ == "__main__":
    main()
