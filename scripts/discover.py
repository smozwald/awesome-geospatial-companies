"""
Discover new geospatial companies via the Anthropic Messages API + server-side web search.

Two discovery modes:
  * ``broad``  -- general web search for geospatial companies that are newly founded / recently funded /
                  freshly appearing in press.
  * ``source`` -- mine specific geospatial news sources, newsletters and job boards (JobsinGIS,
                  Women in Geospatial+, Geoawesome, Sifted/EU-Startups funding feeds, relevant Substacks
                  / Medium publications, etc.) and extract the *companies* mentioned in their recent job
                  posts and funding announcements.

Either mode can be constrained to a ``--region`` (e.g. "France", "Spain", "Europe", "EMEA").

In all cases the model excludes a compact "known set" (names + normalised domains from ``companies.csv``
+ ``candidates.csv``) and excludes non-commercial entities (city councils, government agencies,
universities, research institutes) — this is a list of commercial companies. Discovery is biased toward
sustainability / agritech / Earth-observation-for-climate (the repo owner's focus) while still covering
all 7 categories.

The output is a strict JSON list of ``{name, website, one_line, source_url, why_new}`` objects written
to ``raw_candidates.json`` (shared with ``score.py``).

Note on the API shape: Anthropic's ``tool_choice`` cannot *force* a custom output tool while the
server-side web-search tool is also free to run in the same request. So we enable web search, instruct
the model to emit a single fenced ``json`` block as its final answer, and parse that block defensively.

Run:
    python scripts/discover.py [--mode broad|source] [--region France] [--max N] [--model ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import common  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Default model; override with --model or DISCOVER_MODEL. The cheaper Haiku id is offered as a constant.
DEFAULT_MODEL = os.environ.get("DISCOVER_MODEL", "claude-sonnet-4-6")
CHEAP_MODEL = "claude-haiku-4-5"

# Server-side web-search tool (GA; no beta header). The _20260209 variant (dynamic filtering) is the
# current one and is supported on Sonnet 4.6 / Opus 4.6+; older models would need web_search_20250305.
WEB_SEARCH_TOOL_TYPE = "web_search_20260209"
WEB_SEARCH_TOOL_NAME = "web_search"

# Cost bounds.
DEFAULT_MAX_RESULTS = 25
MAX_WEB_SEARCHES = 8  # cap server-side web searches per run
MAX_TOKENS = 4096

DISCOVERY_MODES = ("broad", "source")

# Curated geospatial sources to mine in `source` mode. The model searches these for recent job listings
# and funding/press posts and extracts the companies behind them.
SOURCES = [
    "Ali Ahmadalipour's Substack newsletters: 'Geospatial Jobs' (geospatial.substack.com) and "
    "'GeoAI Unpacked' (geoaiunpacked.substack.com) — employer companies + funding highlights",
    "Karolína Lehotská's 'GIS Growth Guide' Substack (karomapper.substack.com) — curated GIS/EO jobs",
    "TerraWatch Space Substack (terrawatch.substack.com) — Earth-observation funding & company news",
    "JobsinGIS (jobsingis.com) job board",
    "Women in Geospatial+ (womeningeospatial.org) job board / newsletter",
    "Geoawesome / Geoawesomeness (geoawesome.com) news & funding",
    "Geospatial World (geospatialworld.net) news & funding",
    "GIM International (gim-international.com)",
    "SpaceNews / Via Satellite (Earth-observation funding rounds)",
    "Sifted (sifted.eu) and EU-Startups (eu-startups.com) and Tech.eu — European startup funding",
    "Other geospatial Substacks/Medium (Spatial Tau, Mappery, EarthStuff) that round up funding & jobs",
    "LinkedIn geospatial funding / hiring announcements",
]

# The list covers potential employers & industry hotspots: commercial companies, plus notable research
# institutes and significant public-sector bodies. Trivial local councils that merely use GIS are out.
INCLUDE_ENTITIES = (
    "Include commercial companies, notable research institutes (university EO/GIS labs, national research "
    "centres) and significant public-sector geospatial bodies (national/regional mapping agencies, space "
    "agencies, EO/ocean services). Do NOT include generic local/city councils that merely use GIS."
)

# Shared on-disk hand-off file between discover.py and score.py.
DEFAULT_OUT = os.path.join(common.REPO_ROOT, "raw_candidates.json")

# Keys we expect on every raw candidate object.
RAW_FIELDS = ("name", "website", "one_line", "source_url", "why_new")


# ---------------------------------------------------------------------------
# Known-set / prompt construction
# ---------------------------------------------------------------------------
def build_known_set(limit: int = 800) -> List[str]:
    """Return a compact, de-duplicated list of 'Name (domain)' strings already on file.

    Passed to Claude so it avoids re-suggesting companies we already track. Capped to keep the prompt
    (and therefore token cost) bounded.
    """
    companies = common.load_companies()
    candidates = common.load_candidates()

    seen: set = set()
    out: List[str] = []
    for df, name_col, web_col in (
        (companies, "Company", "Website"),
        (candidates, "Company", "Website"),
    ):
        if df is None or df.empty:
            continue
        for name, url in zip(df.get(name_col, []), df.get(web_col, [])):
            name = (name or "").strip()
            domain = common.normalize_domain(url or "")
            key = common.normalize_name(name) or domain
            if not key or key in seen:
                continue
            seen.add(key)
            label = name if name else domain
            out.append(f"{label} ({domain})" if domain else label)
            if len(out) >= limit:
                return out
    return out


def build_prompt(known: List[str], max_results: int, mode: str = "broad", region: str = "") -> str:
    """Assemble the user prompt for the given mode/region, embedding the known set + JSON contract."""
    categories = ", ".join(common.CATEGORIES)
    known_block = "\n".join(f"- {k}" for k in known) if known else "(none on file yet)"

    region_line = (
        f"Constrain your search to companies based in: {region}.\n\n" if region.strip() else ""
    )

    if mode == "source":
        sources_block = "\n".join(f"- {s}" for s in SOURCES)
        task = (
            "Use the web search tool to mine these geospatial news sources, newsletters and job boards "
            "for the COMPANIES behind their job postings and funding/press announcements. Include the "
            "back-catalogue / archive of these newsletters, not just the latest issue:\n"
            f"{sources_block}\n\n"
            "Extract the employers / funded startups named in those posts — not the publications "
            "themselves."
        )
    else:  # broad
        task = (
            "Use the web search tool to find geospatial companies that are NEWLY FOUNDED, RECENTLY "
            "FUNDED, or NEWLY APPEARING in press/news/announcements (favour the last ~18 months)."
        )

    return f"""You are helping maintain an "awesome geospatial companies" list. {task}

{region_line}Prioritise organisations working on SUSTAINABILITY, AGRITECH, and EARTH-OBSERVATION-FOR-CLIMATE, \
but still cover the full range of these {len(common.CATEGORIES)} categories: {categories}.

{INCLUDE_ENTITIES}

EXCLUDE any company already in this known set (do not re-suggest these):
{known_block}

Find up to {max_results} distinct companies. For each, give:
- name: the company name
- website: the primary homepage URL (https://...)
- one_line: a one-sentence description of what they do
- source_url: the news/press/funding/announcement URL where you found them
- why_new: a short note on why they qualify as new (founded year, funding round, recent press, etc.)

When you have finished searching, output ONLY a single fenced code block of strict JSON, like:

```json
[
  {{"name": "...", "website": "https://...", "one_line": "...", "source_url": "https://...", "why_new": "..."}}
]
```

Do not include any prose outside that fenced JSON block. Use valid JSON (double quotes, no trailing \
commas). If you cannot find anything, output `[]`.
"""


# ---------------------------------------------------------------------------
# Anthropic call + parsing
# ---------------------------------------------------------------------------
def _collect_text(response: Any) -> str:
    """Concatenate the model's natural-language text blocks from a Messages response.

    Web search produces ``server_tool_use`` and ``web_search_tool_result`` blocks interleaved with
    ``text`` blocks; we only want the text the model itself wrote.
    """
    parts: List[str] = []
    for block in getattr(response, "content", []) or []:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", "")
            if text:
                parts.append(text)
    return "\n".join(parts)


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    """Best-effort extraction of a JSON array from model text (fenced block preferred)."""
    if not text:
        return []

    candidates: List[str] = []
    # 1. Fenced ```json ... ``` (or plain ``` ... ```) block.
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    # 2. Fallback: the substring from the first '[' to the last ']'.
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])

    for blob in candidates:
        try:
            data = json.loads(blob)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
        if isinstance(data, dict):  # tolerate a single object
            return [data]
    print("⚠ could not parse a JSON array from the model response", file=sys.stderr)
    return []


def _normalise_raw(item: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Coerce one raw object into the strict 5-field schema; require a name."""
    out = {field: str(item.get(field, "") or "").strip() for field in RAW_FIELDS}
    if not out["name"]:
        return None
    return out


def call_claude(prompt: str, model: str, max_searches: int) -> str:
    """Run the Messages API with web search enabled and return the model's final text.

    Imported lazily so the module compiles / is importable without the anthropic SDK installed.
    """
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        tools=[
            {
                "type": WEB_SEARCH_TOOL_TYPE,
                "name": WEB_SEARCH_TOOL_NAME,
                "max_uses": max_searches,
            }
        ],
        messages=[{"role": "user", "content": prompt}],
    )
    return _collect_text(response)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def discover(
    max_results: int = DEFAULT_MAX_RESULTS,
    model: str = DEFAULT_MODEL,
    max_searches: int = MAX_WEB_SEARCHES,
    mode: str = "broad",
    region: str = "",
) -> List[Dict[str, str]]:
    """Discover up to ``max_results`` new geospatial companies; return the raw candidate dicts."""
    known = build_known_set()
    print(f"Mode={mode} region={region or 'any'}; known set: {len(known)} companies passed to the model.")
    prompt = build_prompt(known, max_results, mode=mode, region=region)

    text = call_claude(prompt, model=model, max_searches=max_searches)
    raw = _extract_json_array(text)

    results: List[Dict[str, str]] = []
    for item in raw:
        norm = _normalise_raw(item)
        if norm is not None:
            results.append(norm)
    if len(results) > max_results:
        results = results[:max_results]

    print(f"Discovered {len(results)} raw candidates.")
    return results


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Discover new geospatial companies via Claude + web search.")
    parser.add_argument("--mode", choices=DISCOVERY_MODES, default="broad", help="Discovery mode.")
    parser.add_argument("--region", default="", help='Restrict to a region, e.g. "France", "EMEA".')
    parser.add_argument("--max", type=int, default=DEFAULT_MAX_RESULTS, help="Max candidates to return.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Anthropic model id (cheap: {CHEAP_MODEL}).")
    parser.add_argument("--searches", type=int, default=MAX_WEB_SEARCHES, help="Max web searches.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output JSON path (shared with score.py).")
    args = parser.parse_args(argv)

    results = discover(
        max_results=args.max, model=args.model, max_searches=args.searches,
        mode=args.mode, region=args.region,
    )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(results)} candidates to {args.out}")


if __name__ == "__main__":
    main()
