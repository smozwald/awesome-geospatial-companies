"""
Repeatable multi-region scan driver.

Runs the discover -> score pipeline across a list of regions and modes in one go, so a monthly scan can
systematically sweep a whole area (e.g. all of Western Europe) rather than a single ad-hoc query. Each
(region, mode) pair calls ``discover.discover(...)`` then ``score.score(...)``, which appends scored
rows to ``data/candidates.csv`` (deduped against everything already on file).

Presets group countries into regions:
    western-europe = UK, Ireland, France, Germany, Netherlands, Belgium, Luxembourg, Switzerland,
                     Austria, Italy, Spain, Portugal

Run (needs ANTHROPIC_API_KEY):
    python scripts/run_scan.py --preset western-europe
    python scripts/run_scan.py --regions "Germany,Netherlands" --modes broad,source --max 20

After it finishes, review data/candidates.csv, then `python scripts/promote.py` &
`python scripts/build_outputs.py --maps`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import discover as discover_mod  # noqa: E402
from scripts import score as score_mod  # noqa: E402

PRESETS = {
    "western-europe": [
        "United Kingdom", "Ireland", "France", "Germany", "Netherlands", "Belgium",
        "Luxembourg", "Switzerland", "Austria", "Italy", "Spain", "Portugal",
    ],
    "nordics": ["Sweden", "Norway", "Finland", "Denmark", "Iceland"],
}


def run(regions: List[str], modes: List[str], max_results: int, model: str, searches: int) -> None:
    raw_path = discover_mod.DEFAULT_OUT
    for region in regions:
        for mode in modes:
            print(f"\n=== discover: region={region!r} mode={mode} ===")
            results = discover_mod.discover(
                max_results=max_results, model=model, max_searches=searches, mode=mode, region=region,
            )
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False)
            if results:
                print(f"=== score: {len(results)} raw candidates ===")
                score_mod.score(in_path=raw_path, model=model)
    print("\nDone. Review data/candidates.csv, then run promote.py + build_outputs.py --maps")


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Run discover+score across many regions/modes.")
    p.add_argument("--preset", choices=sorted(PRESETS), help="Region preset.")
    p.add_argument("--regions", default="", help="Comma-separated regions (overrides/extends preset).")
    p.add_argument("--modes", default="broad,source", help="Comma-separated modes.")
    p.add_argument("--max", type=int, default=20, help="Max candidates per (region, mode).")
    p.add_argument("--model", default=discover_mod.DEFAULT_MODEL, help="Anthropic model id.")
    p.add_argument("--searches", type=int, default=discover_mod.MAX_WEB_SEARCHES, help="Max web searches.")
    args = p.parse_args(argv)

    regions: List[str] = list(PRESETS.get(args.preset, [])) if args.preset else []
    regions += [r.strip() for r in args.regions.split(",") if r.strip()]
    if not regions:
        p.error("provide --preset and/or --regions")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    run(regions, modes, args.max, args.model, args.searches)


if __name__ == "__main__":
    main()
