"""
Promote owner-accepted candidates into the canonical company list.

The owner reviews ``data/candidates.csv`` and sets ``Status`` to ``accepted`` or ``rejected`` on the
``pending`` rows. This script:

  * takes every candidate with ``Status == accepted``,
  * maps its ``Proposed*`` fields onto the ``companies.csv`` schema (marking it ``New = ❗``),
  * appends it to ``data/companies.csv`` (skipping any that are already present by domain/name), and
  * flips the candidate's ``Status`` to ``promoted`` so it stays in the permanent dedup history but is
    never promoted twice.

``rejected`` rows are left untouched — they persist forever as a dedup blocklist. The script is
idempotent: running it again with no new ``accepted`` rows is a no-op.

Run:
    python scripts/promote.py
"""

from __future__ import annotations

import argparse
import sys
import os
from typing import List, Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import common  # noqa: E402


def candidate_to_company(row: pd.Series) -> dict:
    """Map a candidate row's Proposed* fields onto the companies.csv schema."""
    return {
        "Company": str(row.get("Company", "")).strip(),
        "Website": str(row.get("Website", "")).strip(),
        "Category": str(row.get("ProposedCategory", "")).strip(),
        "Focus": str(row.get("ProposedFocus", "")).strip(),
        "Office Size": str(row.get("ProposedOfficeSize", "")).strip() or "S",
        "Address": str(row.get("ProposedAddress", "")).strip(),
        "City": str(row.get("ProposedCity", "")).strip(),
        "Country": str(row.get("ProposedCountry", "")).strip(),
        "New": "❗",
        "Notes": "",
        "Source": common.SOURCE_FORK,
        "QualityScore": str(row.get("QualityScore", "")).strip(),
        "Type": (str(row.get("EntityType", "")).strip() or common.TYPE_COMPANY),
    }


def promote() -> int:
    """Promote accepted candidates. Returns the number of companies added."""
    candidates = common.load_candidates()
    companies = common.load_companies()

    if candidates.empty:
        print("No candidates on file; nothing to promote.")
        return 0

    accepted_mask = candidates["Status"].str.strip().str.lower() == common.STATUS_ACCEPTED
    accepted = candidates[accepted_mask]
    if accepted.empty:
        print("No candidates with Status=accepted; nothing to promote.")
        return 0

    known_domains, known_names = common.known_keys(companies, pd.DataFrame())

    new_company_rows: List[dict] = []
    promoted_idx: List[int] = []
    skipped = 0
    for idx, row in accepted.iterrows():
        domain = common.normalize_domain(str(row.get("Website", "")))
        name_key = common.normalize_name(str(row.get("Company", "")))
        promoted_idx.append(idx)  # flip to 'promoted' even if already present (avoids re-review)

        if (domain and domain in known_domains) or (name_key and name_key in known_names):
            print(f"  - already in companies.csv, skipping add: {row.get('Company')!r}")
            skipped += 1
            continue

        new_company_rows.append(candidate_to_company(row))
        if domain:
            known_domains.add(domain)
        if name_key:
            known_names.add(name_key)
        print(f"  + promoting: {row.get('Company')!r} ({row.get('ProposedCategory') or 'no category'})")

    # Flip accepted -> promoted in the candidates frame and save.
    candidates.loc[promoted_idx, "Status"] = common.STATUS_PROMOTED
    common.save_candidates(candidates)

    if new_company_rows:
        combined = pd.concat(
            [companies, pd.DataFrame(new_company_rows, columns=common.COMPANY_COLUMNS)],
            ignore_index=True,
        )
        common.save_companies(combined)

    print(
        f"Promoted {len(new_company_rows)} new companies "
        f"({skipped} already present, {len(promoted_idx)} candidates marked promoted)."
    )
    return len(new_company_rows)


def main(argv: Optional[List[str]] = None) -> None:
    argparse.ArgumentParser(description="Promote accepted candidates into companies.csv.").parse_args(argv)
    promote()


if __name__ == "__main__":
    main()
