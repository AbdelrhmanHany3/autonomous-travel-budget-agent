"""Six core test cases from the proposal (no API key needed to run)."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from mcp_server.server import (
    calculate_trip_budget,
    get_budget_guidelines,
    save_and_export_itinerary,
    search_flights_and_stays,
)
from rag.build_rag import load_and_chunk_documents


def test_1_normal_trip_search_and_budget() -> None:
    guidelines = json.loads(get_budget_guidelines())
    ist_daily = guidelines["cities"]["IST"]["recommended_daily_total_usd"]
    assert ist_daily == 28, f"Expected IST daily guideline 28 USD, got {ist_daily}"

    raw = search_flights_and_stays("CAI", "IST", "2027-02-10", "2027-02-14", travelers=2, max_nightly_rate=150)
    data = json.loads(raw)
    assert len(data["flights"]) >= 2, "Expected CAI->IST flights"
    assert len(data["hotels"]) >= 2, "Expected IST hotels"

    budget = json.loads(
        calculate_trip_budget(
            flight_total=420,
            hotel_total=312,
            trip_days=4,
            daily_food_transit_per_person=ist_daily,
            travelers=2,
            budget_cap=1200,
            currency="USD",
        )
    )
    assert budget["within_budget"] is True
    assert budget["grand_total"] == round((420 + 312 + 224) * 1.10, 2)
    print("PASS - Test 1: Normal multi-tool trip planning, MCP resource, and exact budget calculation")


def test_2_over_budget_detection() -> None:
    budget = json.loads(
        calculate_trip_budget(
            flight_total=580,
            hotel_total=500,
            trip_days=4,
            daily_food_transit_per_person=28,
            travelers=2,
            budget_cap=1200,
            currency="USD",
        )
    )
    assert budget["within_budget"] is False
    assert budget["surplus_or_deficit"] < 0
    print(f"PASS - Test 2: Over-budget detected cleanly (deficit={budget['surplus_or_deficit']} USD)")


def test_3_invalid_input_validation() -> None:
    try:
        search_flights_and_stays("CA", "IST", "2027-02-14", "2027-02-10", travelers=2, max_nightly_rate=100)
        raise AssertionError("Should have rejected invalid IATA code")
    except ValueError:
        pass

    try:
        calculate_trip_budget(flight_total=100, hotel_total=100, trip_days=2, daily_food_transit_per_person=20, travelers=1, budget_cap=-500)
        raise AssertionError("Should have rejected negative budget")
    except ValueError:
        pass
    print("PASS - Test 3: Invalid airport codes, dates, and negative budgets rejected")


def test_4_empty_results_guidance() -> None:
    raw = search_flights_and_stays("CAI", "IST", "2027-02-10", "2027-02-14", travelers=2, max_nightly_rate=20)
    data = json.loads(raw)
    assert data["hotels"] == []
    assert "loosening" in data["data_note"].lower()
    print("PASS - Test 4: Empty hotel results return graceful relaxation advice")


def test_5_save_declined_safety_check() -> None:
    res = json.loads(save_and_export_itinerary("{}", filename="should_not_exist.json", confirm=False))
    assert res["saved"] is False
    out_file = ROOT_DIR / "outputs" / "should_not_exist.json"
    assert not out_file.exists()
    print("PASS - Test 5: Declining save confirmation prevents writing to disk")


def test_6_rag_documents_and_citations() -> None:
    chunks = load_and_chunk_documents()
    docs_seen = {c.metadata["document_name"] for c in chunks}
    assert len(docs_seen) == 12, f"Expected 12 docs, found {len(docs_seen)}"
    assert all("chunk_id" in c.metadata for c in chunks)
    print(f"PASS - Test 6: Loaded {len(docs_seen)} RAG documents into {len(chunks)} source-tagged chunks")


if __name__ == "__main__":
    test_1_normal_trip_search_and_budget()
    test_2_over_budget_detection()
    test_3_invalid_input_validation()
    test_4_empty_results_guidance()
    test_5_save_declined_safety_check()
    test_6_rag_documents_and_citations()
    print("\nAll 6 core test cases passed.")
