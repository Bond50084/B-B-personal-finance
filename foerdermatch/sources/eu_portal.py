"""Source: EU Funding & Tenders Portal (SEDIA search API).

The portal at https://ec.europa.eu/info/funding-tenders/opportunities/ is a
JavaScript single-page app — there is no server-rendered HTML to scrape.
Instead we call the same public JSON API the portal frontend itself uses:

    POST https://api.tech.ec.europa.eu/search-api/prod/rest/search
         ?apiKey=SEDIA&text=***&pageSize=50&pageNumber=N

    multipart form fields:
        query     JSON filter (status: open / forthcoming)
        languages ["en"]
        sort      {"field": "startDate", "order": "DESC"}

The response is JSON with a ``results`` list; each result carries a
``metadata`` dict whose values are (usually) single-element string lists.
Grant topics and procurement tenders share this index, so we post-filter to
grants in Python (see ``_looks_like_grant``) instead of trusting the
undocumented numeric ``type`` codes.

Design notes
------------
* ``limit`` (default 100) caps the number of programmes per run — the
  "training wheels" requested for the first integration attempts. Pagination
  stops as soon as the limit is reached.
* Per-item error isolation: one malformed result never aborts the run
  (same philosophy as the foerderdatenbank live scraper).
* Probe mode (``python -m sources.eu_portal --probe``) saves one raw API
  page to ``storage/eu_probe.json`` so the actual field names can be
  inspected before/after the EC changes anything. Run this first!
* Data reuse: Commission portal data is public and reusable (Decision
  2011/833/EU); we still send an honest User-Agent and pause between pages.

Field mapping into the FoerderMatch raw-dict contract
-----------------------------------------------------
regions          -> "bundesweit": an EU-wide call is open to applicants in
                    every Bundesland, which is exactly what region_scope
                    'bundesweit' means to the matching filter.
deadline_text    -> latest cut-off formatted as "TT.MM.JJJJ" so the existing
                    German parse_deadline() picks it up unchanged.
eligible_appl.   -> beneficiary text from the API if present, else a generic
                    marker sentence; ingest._COMPANY_KEYWORDS must contain
                    English terms (see patched ingest.py) or the applicant
                    hard filter would silently drop every EU programme.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from config import Settings, settings as default_settings
from utils import clean_text

SEARCH_URL = "https://api.tech.ec.europa.eu/search-api/prod/rest/search"
TOPIC_URL_TEMPLATE = (
    "https://ec.europa.eu/info/funding-tenders/opportunities/portal/"
    "screen/opportunities/topic-details/{identifier}"
)

# SEDIA submission-status codes (stable for years, used by the portal UI):
# 31094501 = Forthcoming, 31094502 = Open for submission, 31094503 = Closed.
STATUS_OPEN_OR_FORTHCOMING = ("31094501", "31094502")
STATUS_LABELS = {
    "31094501": "Forthcoming",
    "31094502": "Open",
    "31094503": "Closed",
}

# Fallback if settings.eu_programme_whitelist is missing (config.py not yet
# updated). The authoritative, env-configurable list lives in config.py.
DEFAULT_PROGRAMME_WHITELIST = (
    "HORIZON", "EIC", "DIGITAL", "LIFE", "CEF", "EDF", "INNOVFUND", "SMP", "EMFAF",
)

_PAGE_SIZE = 50          # portal default; known-good value
_MAX_TEXT_CHARS = 4000   # same cap as the foerderdatenbank scraper


# ---------------------------------------------------------------------------
# HTTP -----------------------------------------------------------------------
# ---------------------------------------------------------------------------


def _fetch_page(session, page_number: int, settings: Settings) -> dict:
    """Fetch one result page from the SEDIA search API.

    Format quirk (verified against working implementations): the multipart
    form parts MUST be sent as JSON *file* parts named "blob" with
    Content-Type application/json — plain text form fields make the backend
    answer with an empty HTTP 500.
    """
    query = {
        "bool": {
            "must": [
                # 0 = tender; 1/2/8 = grant call types (confirmed codes).
                {"terms": {"type": ["1", "2", "8"]}},
                {"terms": {"status": list(STATUS_OPEN_OR_FORTHCOMING)}},
            ]
        }
    }
    sort = {"field": "lastModified", "order": "DESC"}
    response = session.post(
        SEARCH_URL,
        params={
            "apiKey": "SEDIA",
            "text": "***",  # match-all
            "pageSize": str(_PAGE_SIZE),
            "pageNumber": str(page_number),
        },
        files={
            "query": ("blob", json.dumps(query), "application/json"),
            "sort": ("blob", json.dumps(sort), "application/json"),
            "languages": ("blob", json.dumps(["en"]), "application/json"),
        },
        timeout=settings.scraper_timeout_seconds,
    )
    if response.status_code >= 400:
        # Surface the API's own error message — a bare raise_for_status()
        # hides the reason for the failure.
        raise RuntimeError(
            f"HTTP {response.status_code} from SEDIA API: {response.text[:300]!r}"
        )
    return response.json()


# ---------------------------------------------------------------------------
# Result parsing --------------------------------------------------------------
# ---------------------------------------------------------------------------


def _meta(metadata: dict, key: str) -> str:
    """First value of a metadata field (values are usually 1-element lists)."""
    value = (metadata or {}).get(key)
    if isinstance(value, list):
        value = value[0] if value else ""
    return clean_text(str(value)) if value is not None else ""


def _meta_all(metadata: dict, key: str) -> list[str]:
    value = (metadata or {}).get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    return [clean_text(str(item)) for item in value if item]


def _looks_like_grant(metadata: dict) -> bool:
    """Keep grant topics, drop procurement tenders.

    Structural markers are more reliable than the undocumented numeric
    ``type`` codes: grant topics carry a call identifier / type of action,
    tenders carry CPV codes / a contracting authority instead.
    """
    is_tender = bool(_meta(metadata, "cpvCode") or _meta(metadata, "caName"))
    is_grant = bool(
        _meta(metadata, "callIdentifier") or _meta(metadata, "typesOfAction")
    )
    return is_grant and not is_tender


def _format_deadline(metadata: dict) -> str:
    """Latest cut-off as 'TT.MM.JJJJ' (parseable by utils.parse_deadline).

    Multi-stage calls list several ISO datetimes; the final submission
    deadline is the latest one — consistent with parse_deadline(), which
    also keeps the latest date it finds.
    """
    dates = _meta_all(metadata, "deadlineDate") + _meta_all(metadata, "deadlineDates")
    best = ""
    for raw in dates:
        iso = raw[:10]  # "2026-09-02T17:00:00" -> "2026-09-02"
        if len(iso) == 10 and iso[4] == "-" and iso[7] == "-" and iso > best:
            best = iso
    if not best:
        return ""
    year, month, day = best.split("-")
    return f"{day}.{month}.{year}"


def _programme_abbreviation(metadata: dict) -> str:
    """Human-readable programme tag, e.g. 'HORIZON' or 'DIGITAL'.

    The identifier prefix (text before the first '-') is the most robust
    source; frameworkProgramme is often just a numeric CCM2 id.
    """
    identifier = _meta(metadata, "identifier")
    if "-" in identifier:
        return identifier.split("-", 1)[0]
    return identifier


def parse_search_result(result: dict) -> dict | None:
    """Map one SEDIA search result to the FoerderMatch raw-dict shape.

    Returns ``None`` for results that are not usable grant topics.
    """
    metadata = result.get("metadata") or {}
    if not _looks_like_grant(metadata):
        return None

    identifier = _meta(metadata, "identifier")
    title = _meta(metadata, "title") or clean_text(result.get("title"))
    if not identifier or not title:
        return None

    programme = _programme_abbreviation(metadata)
    status = STATUS_LABELS.get(_meta(metadata, "status"), "")
    types_of_action = ", ".join(_meta_all(metadata, "typesOfAction"))

    # Description: the indexed document text; not always the full topic
    # page, but plenty of semantic signal for retrieval.
    content = clean_text(result.get("content"))[:_MAX_TEXT_CHARS]
    summary = clean_text(result.get("summary"))[:600]

    # Beneficiary text if the index provides one; otherwise an honest
    # generic marker (EU calls are, as a rule, open to legal entities
    # including companies — details live in the call documents).
    eligible = _meta(metadata, "beneficiaryAdministration") or _meta(
        metadata, "typeOfBeneficiary"
    )
    if not eligible:
        eligible = (
            "Antragsberechtigung gemäß Call-Dokumenten (EU-Ausschreibung; "
            "in der Regel Rechtspersonen / legal entities, insbesondere "
            "Unternehmen, KMU, Hochschulen und Forschungseinrichtungen)."
        )

    deadline_text = _format_deadline(metadata)
    if deadline_text and status:
        deadline_text = f"{deadline_text} ({status})"

    return {
        "title": f"{title} [{identifier}]",
        "url": TOPIC_URL_TEMPLATE.format(identifier=identifier.lower()),
        "provider": "Europäische Kommission (EU Funding & Tenders Portal)",
        "funding_type": "Zuschuss (EU Call for Proposals)"
        + (f" · {types_of_action}" if types_of_action else ""),
        "funding_area": f"EU-Programm {programme}",
        "regions": "bundesweit",  # EU-weit ⇒ offen für jedes Bundesland
        "eligible_applicants": eligible,
        "objective": summary or content[:400],
        "description": content,
        "deadline_text": deadline_text,
    }


# ---------------------------------------------------------------------------
# Public fetch function (registered in sources/__init__.py) -------------------
# ---------------------------------------------------------------------------


def fetch_eu_programs(
    settings: Settings = default_settings,
    limit: int | None = 100,
    **_: Any,
) -> tuple[list[dict], int]:
    """Fetch up to ``limit`` open/forthcoming EU grant topics.

    Returns ``(raw_programs, error_count)`` — the same contract as
    ``ingest.scrape_foerderdatenbank``.
    """
    import requests  # local import: mock mode must not require network deps

    limit = limit or 100
    # Programme whitelist from config; module-level fallback keeps the source
    # working even if config.py was not updated yet.
    whitelist = tuple(
        getattr(settings, "eu_programme_whitelist", DEFAULT_PROGRAMME_WHITELIST) or ()
    )
    session = requests.Session()
    session.headers.update({"User-Agent": settings.scraper_user_agent})

    raw_programs: list[dict] = []
    errors = 0
    skipped_whitelist = 0
    page_number = 1
    total_results = None

    while len(raw_programs) < limit:
        try:
            payload = _fetch_page(session, page_number, settings)
        except Exception as exc:  # noqa: BLE001 — log and stop paginating
            errors += 1
            print(f"  [eu] page {page_number} FAILED ({exc})", file=sys.stderr)
            break

        results = payload.get("results") or []
        if total_results is None:
            total_results = payload.get("totalResults")
            print(
                f"  [eu] API reports {total_results} open/forthcoming entries; "
                f"fetching up to {limit} grant topics"
                + (f" (whitelist: {', '.join(whitelist)})" if whitelist else "")
            )
        if not results:
            break  # ran out of pages

        for result in results:
            if len(raw_programs) >= limit:
                break
            try:
                metadata = result.get("metadata") or {}
                if whitelist and _programme_abbreviation(metadata).upper() not in whitelist:
                    skipped_whitelist += 1
                    continue
                raw = parse_search_result(result)
            except Exception as exc:  # noqa: BLE001 — isolate bad items
                errors += 1
                print(f"  [eu] skipped one malformed result ({exc})", file=sys.stderr)
                continue
            if raw is not None:
                raw_programs.append(raw)

        page_number += 1
        if len(raw_programs) < limit:
            time.sleep(settings.scraper_delay_seconds)  # polite paging

    print(
        f"  [eu] parsed {len(raw_programs)} grant topic(s), "
        f"{skipped_whitelist} outside whitelist, {errors} error(s)"
    )
    return raw_programs, errors


# ---------------------------------------------------------------------------
# Probe mode -------------------------------------------------------------------
# ---------------------------------------------------------------------------


def _probe(settings: Settings) -> None:
    """Save one raw API page to storage/eu_probe.json for manual inspection."""
    import requests

    settings.ensure_directories()
    session = requests.Session()
    session.headers.update({"User-Agent": settings.scraper_user_agent})
    payload = _fetch_page(session, page_number=1, settings=settings)

    path = settings.storage_dir / "eu_probe.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    results = payload.get("results") or []
    print(f"totalResults: {payload.get('totalResults')}  |  page saved to {path}")
    if results:
        from collections import Counter

        distribution = Counter(
            _programme_abbreviation(r.get("metadata") or {}) or "(none)"
            for r in results
            if isinstance(r, dict)
        )
        print("programme distribution on this page:")
        for programme, count in distribution.most_common():
            print(f"  {programme:<12} {count}")
        metadata = results[0].get("metadata") or {}
        print("metadata keys of first result:")
        print("  " + ", ".join(sorted(metadata.keys())))
        parsed = parse_search_result(results[0])
        print("\nparsed first result:")
        print(json.dumps(parsed, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EU Funding & Tenders Portal source (SEDIA search API)."
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Fetch one raw page, dump it to storage/eu_probe.json, and show "
        "the parsed first result. Run this before the first real ingest.",
    )
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    if args.probe:
        _probe(default_settings)
        return

    programs, errors = fetch_eu_programs(default_settings, limit=args.limit)
    for program in programs[:5]:
        print(f"- {program['title']}  (Frist: {program['deadline_text'] or 'k. A.'})")
    print(f"... {len(programs)} total, {errors} errors")


if __name__ == "__main__":
    main()