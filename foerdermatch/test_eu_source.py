"""Offline end-to-end test of the EU source: mocked SEDIA API -> Chroma -> match.

Run:  python test_eu_source.py
"""

from __future__ import annotations

import json
from unittest.mock import patch

# --- Realistic SEDIA fixture: 3 grants, 1 tender (must be dropped), 1 broken --

_GRANT = lambda ident, title, deadline, content: {  # noqa: E731
    "title": title,
    "content": content,
    "summary": content[:120],
    "metadata": {
        "identifier": [ident],
        "title": [title],
        "callIdentifier": [ident.rsplit("-", 1)[0]],
        "typesOfAction": ["HORIZON-RIA"],
        "status": ["31094502"],
        "startDate": ["2026-05-01T00:00:00"],
        "deadlineDate": [f"{deadline}T17:00:00", "2026-04-15T17:00:00"],
        "frameworkProgramme": ["43108390"],
    },
}

_PAGE_1 = {
    "totalResults": 5,
    "results": [
        _GRANT(
            "HORIZON-CL5-2026-09-D3-01",
            "Energy-efficient manufacturing through waste-heat recovery",
            "2026-09-02",
            "Proposals should demonstrate industrial waste heat recovery, "
            "heat pumps and energy efficiency in manufacturing SMEs. "
            "Legal entities established in EU Member States are eligible.",
        ),
        {   # a procurement tender -> must be filtered out
            "title": "Cleaning services for the Commission buildings",
            "content": "Procurement of cleaning services.",
            "metadata": {
                "identifier": ["OP-2026-CLEAN-01"],
                "cpvCode": ["90910000"],
                "caName": ["European Commission, OIB"],
                "status": ["31094502"],
                "deadlineDate": ["2026-08-01T17:00:00"],
            },
        },
        _GRANT(
            "DIGITAL-2026-AI-08-PREDMAINT",
            "AI-based predictive maintenance for industrial equipment",
            "2026-11-20",
            "Deployment of trustworthy artificial intelligence and machine "
            "learning for predictive maintenance; open to companies "
            "including SMEs and start-ups.",
        ),
        "totally-broken-not-a-dict",  # -> must be isolated as 1 error
    ],
}
_PAGE_2 = {
    "totalResults": 6,
    "results": [
        _GRANT(
            "EIC-2026-ACCELERATOR-01",
            "EIC Accelerator: breakthrough innovation scale-up",
            "2027-03-05",
            "Grant and equity support for start-ups and SMEs scaling "
            "breakthrough deep-tech innovation in Europe.",
        ),
        _GRANT(  # valid grant, but outside the programme whitelist -> dropped
            "ERASMUS-EDU-2026-PEX-TEACH-ACA",
            "Erasmus+ Teacher Academies",
            "2026-10-10",
            "Partnerships between teacher education providers.",
        ),
    ],
}
_EMPTY = {"totalResults": 6, "results": []}


class _FakeResponse:
    status_code = 200
    text = ""
    def __init__(self, payload):
        self._payload = payload
    def raise_for_status(self):
        pass
    def json(self):
        return self._payload


def _fake_post(self, url, params=None, files=None, timeout=None):
    page = int(params["pageNumber"])
    assert params["apiKey"] == "SEDIA" and params["text"] == "***"
    # Parts must be JSON *file* parts: ("blob", <json>, "application/json")
    for part in ("query", "sort", "languages"):
        name, payload, ctype = files[part]
        assert name == "blob" and ctype == "application/json", files[part]
        json.loads(payload)
    query = json.loads(files["query"][1])["bool"]["must"]
    assert {"terms": {"type": ["1", "2", "8"]}} in query  # grants only
    return _FakeResponse({1: _PAGE_1, 2: _PAGE_2}.get(page, _EMPTY))


def test() -> None:
    import requests

    with patch.object(requests.Session, "post", _fake_post), \
         patch("time.sleep", lambda *_: None):

        # 1) Source alone: limiter, tender filter, error isolation ----------
        from sources.eu_portal import fetch_eu_programs
        from config import settings

        programs, errors = fetch_eu_programs(settings, limit=2)
        assert len(programs) == 2, f"limiter broken: {len(programs)}"
        programs, errors = fetch_eu_programs(settings, limit=100)
        assert len(programs) == 3, f"expected 3 whitelisted grants, got {len(programs)}"
        assert errors == 1, f"broken item not isolated: {errors}"
        assert not any("ERASMUS" in p["title"] for p in programs), "whitelist broken"
        assert all("topic-details" in p["url"] for p in programs)
        assert programs[0]["deadline_text"].startswith("02.09.2026"), programs[0]["deadline_text"]
        print("[1/4] fetch: limiter, tender-filter, error isolation ... OK")

        # 2) Full ingestion into Chroma ------------------------------------
        from ingest import run_ingestion, list_indexed_programs
        stats = run_ingestion(settings, source="eu", limit=100, rebuild=True)
        assert stats["new"] == 3 and stats["errors"] == 1, stats
        indexed = list_indexed_programs(settings)
        assert len(indexed) == 3
        sample = next(p for p in indexed if "HORIZON-CL5" in p["title"])
        assert sample["regions"] == "bundesweit"
        assert sample["eligible_companies"] is True, "EN keywords not applied!"
        assert sample["deadline_iso"] == "2026-09-02", sample["deadline_iso"]
        assert sample["deadline_ts"] > 0
        print("[2/4] ingest: normalize + upsert + metadata ................ OK")

        # 3) Re-ingest: change detection must report 3 unchanged -----------
        stats = run_ingestion(settings, source="eu", limit=100)
        assert stats["unchanged"] == 3 and stats["new"] == 0, stats
        print("[3/4] re-ingest: diff/change detection ..................... OK")

        # 4) Match a demo client against the EU programmes ------------------
        import database
        from matching_engine import MatchingEngine

        database.init_db(settings)
        existing = database.find_client_by_name(settings, "Müller Maschinenbau GmbH")
        client_id = existing["client_id"] if existing else database.add_client(
            settings,
            company_name="Müller Maschinenbau GmbH",
            industry="Maschinenbau",
            state="NRW",
            project_description=(
                "Wir wollen unsere Fertigung modernisieren, Abwärme aus der "
                "Produktion zurückgewinnen (waste heat recovery) und die "
                "Energieeffizienz unserer Werkzeugmaschinen steigern."
            ),
        )
        engine = MatchingEngine(settings)
        report, candidates, _ = engine.match(client_id, k=3, save=False)
        assert candidates, "hard filters dropped all EU programmes!"
        titles = [c.title for c in candidates]
        assert any("HORIZON-CL5" in t for t in titles), titles
        print("[4/4] match: EU programmes pass region/applicant/deadline .. OK")
        print("\ntop candidate:", titles[0])
        print("similarity   :", candidates[0].similarity)

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    test()