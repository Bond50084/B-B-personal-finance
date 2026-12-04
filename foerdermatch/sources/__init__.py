"""Source registry — one module per external data source.

Every source module exposes a single fetch function with the contract

    fetch(settings, limit: int | None = None, **kwargs) -> tuple[list[dict], int]

returning ``(raw_programs, error_count)``, where each raw programme dict has
the same shape that ``ingest.normalize_program()`` already understands
(title, url, provider, funding_type, funding_area, regions,
eligible_applicants, objective, description, deadline_text).

Adding a new source (a Land, another EU agency, ...) is therefore:
  1. create ``sources/<name>.py`` with a ``fetch_<name>_programs`` function,
  2. register it in ``SOURCES`` below,
  3. done — ``python main.py ingest --source <name>`` works, and the diff-based
     upsert / change detection in ``ingest.py`` applies unchanged.
"""

from __future__ import annotations

from sources.eu_portal import fetch_eu_programs

# name (CLI value) -> fetch function
SOURCES = {
    "eu": fetch_eu_programs,
}