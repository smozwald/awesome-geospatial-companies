"""
Shared helpers for the automated company-list pipeline.

Holds the CSV schemas, load/save helpers, website-domain normalisation (used for hard dedup), and a
lazily-loaded local sentence-transformer embedding helper (used for soft/semantic dedup). Keeping these
in one place means ``bootstrap_from_readme``, ``discover``, ``score``, ``promote`` and ``build_outputs``
all agree on column names and dedup logic.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Optional, Sequence
from urllib.parse import urlparse

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
COMPANIES_CSV = os.path.join(DATA_DIR, "companies.csv")
CANDIDATES_CSV = os.path.join(DATA_DIR, "candidates.csv")
GEOCODE_CACHE = os.path.join(DATA_DIR, "geocode_cache.json")
README = os.path.join(REPO_ROOT, "README.md")

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
# Canonical company list (source of truth). Mirrors what conversion.py expects, plus provenance:
#   Source       -- "original" (bootstrapped from the upstream list) or "fork" (added by this fork's
#                   discovery pipeline).
#   QualityScore -- the 0-1 score from the scoring model; only set for fork-sourced companies.
COMPANY_COLUMNS = [
    "Company",
    "Website",
    "Category",
    "Focus",
    "Office Size",
    "Address",
    "City",
    "Country",
    "New",
    "Notes",
    "Source",
    "QualityScore",
    "Type",
]

# Provenance values for the Source column.
SOURCE_ORIGINAL = "original"
SOURCE_FORK = "fork"

# Entity Type values (the list now includes research institutes & public-sector bodies, not just firms).
TYPE_COMPANY = "company"
TYPE_RESEARCH = "research"
TYPE_PUBLIC = "public_sector"
# README marker per non-company type (company has none).
TYPE_MARKER = {TYPE_RESEARCH: "🎓", TYPE_PUBLIC: "🏛️"}

# The 7 valid categories (must match conversion.CATEGORY_EMOJI keys).
CATEGORIES = [
    "Earth Observation",
    "GIS / Spatial",
    "Climate",
    "UAV / Aerial",
    "Digital Farming",
    "Webmap / Cartography",
    "Satellite Operator",
]

# Review queue. One row per discovered candidate; rejected rows persist forever as a dedup blocklist.
CANDIDATE_COLUMNS = [
    "Company",
    "Website",
    "Domain",
    "DiscoveredDate",
    "Source",
    "ProposedCategory",
    "ProposedFocus",
    "ProposedCountry",
    "ProposedCity",
    "ProposedAddress",
    "ProposedOfficeSize",
    "EntityType",
    "GeoConfidence",
    "SustainabilityScore",
    "QualityScore",
    "Reasoning",
    "Status",
]

# Allowed values of the candidate Status column.
STATUS_PENDING = "pending"
STATUS_ACCEPTED = "accepted"
STATUS_REJECTED = "rejected"
STATUS_PROMOTED = "promoted"
STATUSES = {STATUS_PENDING, STATUS_ACCEPTED, STATUS_REJECTED, STATUS_PROMOTED}


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------
def load_companies(path: str = COMPANIES_CSV) -> pd.DataFrame:
    """Load the canonical company list, or an empty frame with the right columns if absent."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=COMPANY_COLUMNS)
    df = pd.read_csv(path, dtype=str).fillna("")
    return df.reindex(columns=COMPANY_COLUMNS, fill_value="")


def save_companies(df: pd.DataFrame, path: str = COMPANIES_CSV) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = df.reindex(columns=COMPANY_COLUMNS, fill_value="")
    df.to_csv(path, index=False)


def load_candidates(path: str = CANDIDATES_CSV) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    df = pd.read_csv(path, dtype=str).fillna("")
    return df.reindex(columns=CANDIDATE_COLUMNS, fill_value="")


def save_candidates(df: pd.DataFrame, path: str = CANDIDATES_CSV) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = df.reindex(columns=CANDIDATE_COLUMNS, fill_value="")
    df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Dedup helpers
# ---------------------------------------------------------------------------
def normalize_domain(url: str) -> str:
    """
    Reduce a website URL to a comparable hostname for hard dedup.

    Lowercases, drops the scheme and any leading ``www.``, and strips a trailing slash/path so that
    e.g. ``https://www.Example.com/about`` and ``example.com`` compare equal.
    """
    if not url or not isinstance(url, str):
        return ""
    url = url.strip()
    if not url:
        return ""
    if "//" not in url:
        url = "https://" + url
    host = urlparse(url).netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host.split(":")[0].strip()


def normalize_name(name: str) -> str:
    """Loose company-name key for dedup: lowercased alphanumerics only."""
    if not isinstance(name, str):
        return ""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def known_keys(companies: pd.DataFrame, candidates: pd.DataFrame) -> tuple[set, set]:
    """Return (known_domains, known_name_keys) across both the live list and the candidate history."""
    domains, names = set(), set()
    for df, web_col, name_col in (
        (companies, "Website", "Company"),
        (candidates, "Website", "Company"),
    ):
        if df is None or df.empty:
            continue
        for url in df.get(web_col, pd.Series(dtype=str)):
            d = normalize_domain(url)
            if d:
                domains.add(d)
        for nm in df.get(name_col, pd.Series(dtype=str)):
            k = normalize_name(nm)
            if k:
                names.add(k)
    return domains, names


# ---------------------------------------------------------------------------
# Local embeddings (free, runs on the CI runner — no API key)
# ---------------------------------------------------------------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL_NAME)


def embed(texts: Sequence[str]):
    """Return L2-normalised embeddings (numpy array) for a list of texts."""
    import numpy as np

    if len(texts) == 0:
        return np.zeros((0, 384), dtype="float32")
    vecs = _embedder().encode(
        list(texts), normalize_embeddings=True, show_progress_bar=False
    )
    return np.asarray(vecs, dtype="float32")


def max_cosine_similarity(query_vec, matrix) -> tuple[float, Optional[int]]:
    """Best cosine similarity (and its row index) of one query vector against a matrix of vectors."""
    import numpy as np

    if matrix is None or len(matrix) == 0:
        return 0.0, None
    sims = matrix @ query_vec  # both are L2-normalised => dot product == cosine
    idx = int(np.argmax(sims))
    return float(sims[idx]), idx
