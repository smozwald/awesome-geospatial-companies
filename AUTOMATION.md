# Automated company list & map pipeline

This fork keeps the list, README and map up to date **automatically** — monthly, or on demand. Below is
how it works and how to operate it.

## Overview

```
                 ┌──────────────┐   Claude + web search    ┌─────────────────────┐
   monthly cron  │  discover.py │ ───────────────────────▶ │  raw_candidates.json│
   or manual ───▶│              │                          └──────────┬──────────┘
   (owner only)  └──────────────┘                                     │
                                                                      ▼
                 ┌──────────────┐  domain+embedding dedup   ┌─────────────────────┐
                 │   score.py   │  + Claude categorisation  │ data/candidates.csv │  ← you review here
                 └──────────────┘ ────────────────────────▶ │ (pending/accepted/  │
                                        opens a PR           │  rejected/promoted) │
                                                             └──────────┬──────────┘
                          you set Status = accepted / rejected, merge   │
                                                                        ▼
                 ┌──────────────┐                          ┌─────────────────────┐
                 │  promote.py  │  accepted ──▶ companies   │ data/companies.csv  │ ← source of truth
                 └──────────────┘                          └──────────┬──────────┘
                 ┌──────────────┐                                     │
                 │build_outputs │  regenerate ◀──────────────────────┘
                 │     .py      │ ──▶ README.md + companies.kml + companies.geojson
                 └──────────────┘
```

**`data/companies.csv` is the single source of truth.** `README.md`, `companies.kml` and
`companies.geojson` are generated from it — do not hand-edit the company tables in the README (edit the
CSV instead, between the `<!-- COMPANIES:START -->` / `<!-- COMPANIES:END -->` markers is auto-managed).

## Scoring & provenance

Every company in `data/companies.csv` carries two provenance columns:

| Column | Meaning |
|---|---|
| `Source` | `original` = bootstrapped from the upstream list; `fork` = discovered & added by this fork's pipeline. |
| `QualityScore` | The 0–1 score from the scoring step. Set for `fork` entries; blank for `original` ones. |
| `Type` | `company` (commercial firm), `research` (🎓 institute/lab) or `public_sector` (🏛️ agency/body). Non-`company` entries are marked in the README. |

**How a candidate is scored.** `scripts/score.py` sends each discovered company to Claude, which returns
a structured assessment:

- `is_geospatial` + `confidence` — is it genuinely a geospatial / EO / GIS / mapping / aerial / satellite
  / digital-farming company?
- `entity_type` — `company`, `research` or `public_sector` are all kept (the list covers potential
  employers & industry hotspots); only `other` is rejected. Generic local councils that merely *use*
  GIS score low on quality and drop out that way, rather than via a hard filter.
- `category` (one of the 7), proposed `focus`, office size, country/city/address.
- `SustainabilityScore` (0–1) — how sustainability / agritech / climate focused (the repo's emphasis).
- **`QualityScore` (0–1)** — overall notability / fit for the list, judged from funding, traction,
  distinctiveness and how clearly geospatial it is.

Before scoring, candidates are de-duplicated against the existing list by website domain, by company
name, and by **semantic similarity** (local embeddings) — this also catches near-duplicates and
look-alikes.

**Acceptance policy** (`AUTO_ACCEPT_QUALITY` / `AUTO_REJECT_QUALITY` in `score.py`):

| QualityScore | Status | What happens |
|---|---|---|
| ≥ 0.90 | `accepted` | auto-promoted into the list on the next release |
| 0.70 – 0.90 | `pending` | left for you to `accept` / `reject` in the review PR |
| < 0.70 | `rejected` | not added — **but still recorded** in `candidates.csv` so it can catch your eye and so it won't resurface in future scans |

Non-commercial / non-geospatial candidates are rejected regardless of score. Adjust the thresholds by
editing the two constants in `scripts/score.py`.

## One-time setup

1. **Add the API key.** Repo → Settings → Secrets and variables → Actions → New repository secret:
   - Name: `ANTHROPIC_API_KEY`
   - Value: your Anthropic API key (this is the **only** secret needed; embeddings run locally for free).
2. **Allow Actions to open PRs.** Repo → Settings → Actions → General → Workflow permissions →
   enable *“Allow GitHub Actions to create and approve pull requests.”*

That's it. Manual runs (`workflow_dispatch`) are restricted by GitHub to users with write access, so only
you can trigger a scan.

## The monthly cycle

1. **Scan** (`.github/workflows/scan.yml`) runs on the 1st of each month (or when you click *Run
   workflow*). It discovers new companies, scores them, and opens a PR titled
   *“🛰️ Monthly scan: review new candidate companies.”*
2. **Review.** Open `data/candidates.csv` in that PR. For each `pending` row, set `Status` to:
   - `accepted` — it'll be added to the list, **or**
   - `rejected` — it'll be remembered forever and never suggested again.
   Useful columns: `SustainabilityScore` (0–1, your agritech/sustainability focus), `QualityScore`,
   `GeoConfidence`, `Reasoning`. Borderline finds are left `pending` for exactly this call.
3. **Merge** the PR (or just commit your status edits to `master`).
4. **Release** (`.github/workflows/release.yml`) fires automatically on the data change: it promotes
   `accepted` rows into `data/companies.csv`, flips them to `promoted`, and regenerates `README.md`,
   `companies.kml` and `companies.geojson`.
5. **Refresh the map (~1 click).** Google MyMaps has no API, so the Action can't push to it. Open your
   MyMaps, and on the company layer choose **Re-import / replace** with the updated `companies.kml`
   (download it from the repo). That keeps the MyMaps look with one manual step a month.

## Running locally

```bash
pip install .                                  # installs all pipeline deps
export ANTHROPIC_API_KEY=sk-ant-...

python scripts/discover.py --max 25            # -> raw_candidates.json
python scripts/score.py                        # -> appends to data/candidates.csv
#   ...edit Status values in data/candidates.csv...
python scripts/promote.py                      # accepted -> data/companies.csv
python scripts/build_outputs.py --maps         # README + companies.kml + companies.geojson
```

`python scripts/build_outputs.py` (without `--maps`) rebuilds only the README and needs no network.

## Re-bootstrapping the data (rarely needed)

`data/companies.csv` was reconstructed once from the README via
`python scripts/bootstrap_from_readme.py`. You shouldn't need to run it again — the CSV is now the
source of truth — but it's there if the CSV is ever lost.

## Cost & tuning

- Embeddings (`sentence-transformers`, local) cost **$0** and need no key.
- Claude usage is a monthly scan only — typically a few dollars at most. Lower it by passing
  `--model claude-haiku-4-5` and a smaller `--searches` cap when running the scan.
