"""
ONE-TIME bootstrap: reconstruct the canonical ``data/companies.csv`` by parsing the existing README.

The upstream Google Sheet belongs to chrieke and cannot be exported, so the README's generated tables
are the only complete copy of the data this fork owns. This script inverts the formatting applied by
``conversion.format_table`` / ``conversion.table_to_markdown`` so that rebuilding the README from the
resulting CSV reproduces (near-)identical tables.

Run once:  python scripts/bootstrap_from_readme.py
"""

from __future__ import annotations

import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from conversion import CATEGORY_EMOJI  # noqa: E402
from scripts import common  # noqa: E402

# Section header, e.g. "## :angola: Angola" (all but the first have a leading space).
RE_SECTION = re.compile(r"^\s*##\s*:([^:]+):\s*(.+?)\s*$")
# Company cell: [Name](url) optionally followed by the ❗ "new" marker.
RE_COMPANY = re.compile(r"\[(?P<name>.+)\]\((?P<url>[^)]*)\)\s*(?P<new>❗)?\s*$")
# One office within the "Size & City" cell: **S** (H) [📍 City](gmaps_url)
# The gmaps URL may itself contain "()" in the address, so we can't stop at the first ")".
# Every address is built by joining words with a trailing "+", so the markdown link's closing ")"
# is always preceded by "+", while parentheses inside the address never are. Anchor on "+)".
RE_OFFICE = re.compile(
    r"\*\*(?P<size>[A-Z])\*\*(?P<suffix>.*?)\[📍\s*(?P<city>[^\]]+)\]\((?P<url>https?://[^\s]*?\+)\)"
)

# emoji -> category (inverse of conversion.CATEGORY_EMOJI)
EMOJI_CATEGORY = {emoji: cat for cat, emoji in CATEGORY_EMOJI.items()}


def parse_focus(cell: str) -> tuple[str, str]:
    """Split a Focus cell '<emoji> <text>' into (category, focus_text)."""
    for emoji, category in EMOJI_CATEGORY.items():
        if cell.startswith(emoji):
            return category, cell[len(emoji) :].strip()
    # Fallback: first whitespace-separated token treated as the emoji.
    parts = cell.split(" ", 1)
    emoji = parts[0]
    return EMOJI_CATEGORY.get(emoji, ""), (parts[1].strip() if len(parts) > 1 else "")


def parse_offices(cell: str) -> list[dict]:
    """Parse the (possibly multi-office, <br />-joined) 'Size & City' cell into office dicts."""
    offices = []
    for segment in cell.split("<br />"):
        m = RE_OFFICE.search(segment)
        if not m:
            continue
        office_size = (m.group("size") + m.group("suffix")).strip()
        address = m.group("url").split("search/")[-1].replace("+", " ").strip()
        offices.append(
            {
                "Office Size": office_size,
                "City": m.group("city").strip(),
                "Address": address,
            }
        )
    return offices


def split_row(line: str) -> list[str]:
    """Split a markdown '| a | b | c |' row into its trimmed cells."""
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells


def parse_readme(readme_path: str) -> pd.DataFrame:
    rows: list[dict] = []
    country = None

    with open(readme_path, encoding="utf-8") as f:
        for line in f:
            section = RE_SECTION.match(line)
            if section:
                country = section.group(2).strip()
                continue
            if country is None or "📍" not in line or "|" not in line:
                continue  # not a company data row

            cells = split_row(line)
            if len(cells) < 3:
                continue
            company_cell, sizecity_cell, focus_cell = cells[0], cells[1], cells[2]

            mc = RE_COMPANY.match(company_cell)
            if not mc:
                print(f"  ⚠ could not parse company cell: {company_cell!r}")
                continue
            name = mc.group("name").strip()
            website = mc.group("url").strip()
            new = "❗" if mc.group("new") else ""

            category, focus = parse_focus(focus_cell)
            offices = parse_offices(sizecity_cell)
            if not offices:
                print(f"  ⚠ no offices parsed for {name!r}: {sizecity_cell!r}")
                continue

            for office in offices:
                rows.append(
                    {
                        "Company": name,
                        "Website": website,
                        "Category": category,
                        "Focus": focus,
                        "Office Size": office["Office Size"],
                        "Address": office["Address"],
                        "City": office["City"],
                        "Country": country,
                        "New": new,
                        "Notes": "",
                        "Source": common.SOURCE_ORIGINAL,
                        "QualityScore": "",
                        "Type": common.TYPE_COMPANY,
                    }
                )

    return pd.DataFrame(rows, columns=common.COMPANY_COLUMNS)


def main():
    df = parse_readme(common.README)
    if df.empty:
        raise SystemExit("No companies parsed — check README format / regexes.")

    common.save_companies(df)

    print(f"Wrote {common.COMPANIES_CSV}")
    print(f"  Office rows:       {len(df)}")
    print(f"  Unique companies:  {df['Company'].nunique()}")
    print(f"  Countries:         {df['Country'].nunique()}")
    missing_cat = df[df["Category"] == ""]
    if len(missing_cat):
        print(f"  ⚠ {len(missing_cat)} rows with unrecognised category (focus emoji)")
    print("\nCategory counts:")
    print(df["Category"].value_counts().to_string())


if __name__ == "__main__":
    main()
