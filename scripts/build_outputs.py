"""
Regenerate the published artefacts from the canonical ``data/companies.csv``.

Outputs:
  * README.md   -- the country tables, rewritten in place between the
                   ``<!-- COMPANIES:START -->`` / ``<!-- COMPANIES:END -->`` sentinels (reusing the
                   formatting helpers in ``conversion.py``). The hand-written header/footer is preserved.
  * companies.kml      -- one placemark per office, category-styled; this is the file the repo owner
                          imports / refreshes into Google MyMaps (semi-automatic map update).
  * companies.geojson  -- the same points as GeoJSON, for any other viewer.

The README rebuild needs no network. The KML/GeoJSON build geocodes any new addresses via the free
Nominatim service (rate-limited, cached in ``data/geocode_cache.json``) and is only run with ``--maps``.

Run:
    python scripts/build_outputs.py            # README only (offline)
    python scripts/build_outputs.py --maps     # README + companies.kml + companies.geojson (geocodes)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import conversion  # noqa: E402
from scripts import common  # noqa: E402

START_MARKER = "<!-- COMPANIES:START -->"
END_MARKER = "<!-- COMPANIES:END -->"

KML_PATH = os.path.join(common.REPO_ROOT, "companies.kml")
GEOJSON_PATH = os.path.join(common.REPO_ROOT, "companies.geojson")

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_UA = "awesome-geospatial-companies/1.0 (https://github.com/smozwald/awesome-geospatial-companies)"

# Category -> KML pin colour (aabbggrr) + GeoJSON hex, loosely matching the README emoji theme.
CATEGORY_COLOR = {
    "Earth Observation": ("ff5081ff", "#ff8150"),
    "GIS / Spatial": ("ff4caf50", "#50af4c"),
    "Climate": ("ffd0d0d0", "#d0d0d0"),
    "UAV / Aerial": ("fff0a000", "#00a0f0"),
    "Digital Farming": ("ff37a937", "#37a937"),
    "Webmap / Cartography": ("ffc07820", "#2078c0"),
    "Satellite Operator": ("ff2020e0", "#e02020"),
}


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------
def build_company_markdown(df: pd.DataFrame) -> str:
    """Reuse conversion.py to turn the company frame into the chapter links + country tables block."""
    formatted = conversion.format_table(df.copy())
    formatted = formatted[["Company", "Size & City", "Focus", "Country"]]
    chapter_links, markdown_string = conversion.table_to_markdown(formatted)
    return chapter_links + "\n\n" + markdown_string


def replace_between_markers(readme: str, new_block: str) -> str:
    """Replace the text between the START/END markers, keeping the markers themselves."""
    if START_MARKER not in readme or END_MARKER not in readme:
        raise SystemExit(
            f"README is missing the {START_MARKER} / {END_MARKER} sentinels — add them once around "
            "the generated company tables."
        )
    pattern = re.compile(
        re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER), re.DOTALL
    )
    return pattern.sub(f"{START_MARKER}\n\n{new_block}\n{END_MARKER}", readme)


def update_company_count(readme: str, n_companies: int) -> str:
    """Keep the 'List of N+ geospatial companies' headline in sync with the real count."""
    return re.sub(
        r"List of [\d,]+\+ geospatial companies",
        f"List of {n_companies}+ geospatial companies",
        readme,
        count=1,
    )


def build_readme(df: pd.DataFrame) -> None:
    conversion.validate_no_empty(df)
    with open(common.README, encoding="utf-8") as f:
        readme = f.read()

    block = build_company_markdown(df)
    readme = replace_between_markers(readme, block)
    readme = update_company_count(readme, int(df["Company"].nunique()))

    with open(common.README, "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"Updated {common.README} ({df['Company'].nunique()} companies, {len(df)} offices).")


# ---------------------------------------------------------------------------
# Geocoding (Nominatim, cached)
# ---------------------------------------------------------------------------
def load_geocode_cache() -> Dict[str, Optional[List[float]]]:
    if os.path.exists(common.GEOCODE_CACHE):
        with open(common.GEOCODE_CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_geocode_cache(cache: Dict[str, Optional[List[float]]]) -> None:
    os.makedirs(os.path.dirname(common.GEOCODE_CACHE), exist_ok=True)
    with open(common.GEOCODE_CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=0, ensure_ascii=False)


def geocode_query(row: pd.Series) -> str:
    """Build a geocoding query string, preferring the full address, then city+country."""
    address = str(row.get("Address", "") or "").strip()
    if address:
        return address
    city = str(row.get("City", "") or "").strip()
    country = str(row.get("Country", "") or "").strip()
    return ", ".join(p for p in (city, country) if p)


def geocode(query: str, cache: Dict[str, Optional[List[float]]]) -> Optional[List[float]]:
    """Return [lon, lat] for a query, using/refreshing the on-disk cache. None if not found."""
    if not query:
        return None
    if query in cache:
        return cache[query]

    import requests

    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"q": query, "format": "json", "limit": 1},
            headers={"User-Agent": NOMINATIM_UA},
            timeout=15,
        )
        time.sleep(1.0)  # Nominatim usage policy: max 1 request/second
        resp.raise_for_status()
        data = resp.json()
        result = [float(data[0]["lon"]), float(data[0]["lat"])] if data else None
    except Exception as exc:  # network/parse errors: cache the miss, keep going
        print(f"  ⚠ geocode failed for {query!r}: {exc}", file=sys.stderr)
        result = None

    cache[query] = result
    return result


# ---------------------------------------------------------------------------
# KML / GeoJSON
# ---------------------------------------------------------------------------
def collect_points(df: pd.DataFrame) -> Tuple[List[dict], int]:
    """Geocode each office row; return point dicts and the count that failed to geocode."""
    cache = load_geocode_cache()
    points: List[dict] = []
    missing = 0
    try:
        for _, row in df.iterrows():
            coords = geocode(geocode_query(row), cache)
            if not coords:
                missing += 1
                continue
            points.append(
                {
                    "lon": coords[0],
                    "lat": coords[1],
                    "company": str(row.get("Company", "")),
                    "category": str(row.get("Category", "")),
                    "focus": str(row.get("Focus", "")),
                    "website": str(row.get("Website", "")),
                    "city": str(row.get("City", "")),
                    "country": str(row.get("Country", "")),
                    "office_size": str(row.get("Office Size", "")),
                }
            )
    finally:
        save_geocode_cache(cache)
    return points, missing


def write_kml(points: List[dict]) -> None:
    styles = "".join(
        f'<Style id="{escape(cat)}"><IconStyle><color>{color[0]}</color>'
        f'<Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon>'
        f"</IconStyle></Style>\n"
        for cat, color in CATEGORY_COLOR.items()
    )
    placemarks = []
    for p in points:
        desc = f"{p['focus']}<br/><a href=\"{escape(p['website'])}\">{escape(p['website'])}</a>"
        style_url = f"#{p['category']}" if p["category"] in CATEGORY_COLOR else ""
        placemarks.append(
            "<Placemark>"
            f"<name>{escape(p['company'])}</name>"
            f"<description><![CDATA[{desc}]]></description>"
            + (f"<styleUrl>{escape(style_url)}</styleUrl>" if style_url else "")
            + f"<Point><coordinates>{p['lon']},{p['lat']},0</coordinates></Point>"
            "</Placemark>"
        )
    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n'
        "<name>Awesome Geospatial Companies</name>\n"
        f"{styles}"
        + "\n".join(placemarks)
        + "\n</Document></kml>\n"
    )
    with open(KML_PATH, "w", encoding="utf-8") as f:
        f.write(kml)
    print(f"Wrote {KML_PATH} ({len(points)} placemarks).")


def write_geojson(points: List[dict]) -> None:
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]},
            "properties": {
                "company": p["company"],
                "category": p["category"],
                "focus": p["focus"],
                "website": p["website"],
                "city": p["city"],
                "country": p["country"],
                "office_size": p["office_size"],
                "color": CATEGORY_COLOR.get(p["category"], ("", "#777777"))[1],
            },
        }
        for p in points
    ]
    fc = {"type": "FeatureCollection", "features": features}
    with open(GEOJSON_PATH, "w", encoding="utf-8") as f:
        json.dump(fc, f, indent=1, ensure_ascii=False)
    print(f"Wrote {GEOJSON_PATH} ({len(features)} features).")


def build_maps(df: pd.DataFrame) -> None:
    points, missing = collect_points(df)
    if missing:
        print(f"  ⚠ {missing} office rows could not be geocoded and were skipped.")
    write_kml(points)
    write_geojson(points)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate README tables, companies.kml, companies.geojson.")
    parser.add_argument("--csv", default=common.COMPANIES_CSV, help="Company list CSV.")
    parser.add_argument("--maps", action="store_true", help="Also build companies.kml + companies.geojson (geocodes).")
    args = parser.parse_args(argv)

    df = common.load_companies(args.csv)
    if df.empty:
        raise SystemExit(f"No companies found in {args.csv}; run bootstrap_from_readme.py first.")

    build_readme(df)
    if args.maps:
        build_maps(df)


if __name__ == "__main__":
    main()
