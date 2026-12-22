"""FastMCP server exposing travel tools and budget guidelines over stdio."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from fastmcp import FastMCP
from schemas import BudgetBreakdown, TravelItinerary

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(ROOT_DIR / "outputs")))

mcp = FastMCP("travel-mcp-server")


def _load_json(filename: str) -> Dict[str, Any]:
    path = DATA_DIR / filename
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _validate_iata(code: str, field_name: str) -> str:
    clean = code.strip().upper()
    if len(clean) != 3 or not clean.isalpha():
        raise ValueError(f"{field_name} must be a 3-letter IATA code (e.g., CAI, IST).")
    return clean


def _validate_dates(start_date: str, end_date: str) -> int:
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Dates must use YYYY-MM-DD format.") from exc
    if end <= start:
        raise ValueError("end_date must be after start_date.")
    return (end - start).days


@mcp.resource("travel://budget-guidelines")
def get_budget_guidelines() -> str:
    """Read-only resource returning average daily food and transit costs per city."""
    data = _load_json("budget_guidelines.json")
    return json.dumps(data, indent=2)


@mcp.tool()
def search_flights_and_stays(
    origin: str,
    destination: str,
    start_date: str,
    end_date: str,
    travelers: int = 1,
    max_nightly_rate: float = 200.0,
) -> str:
    """Search flights and hotels from the local cached dataset.

    Args:
        origin: 3-letter departure airport code (e.g. CAI).
        destination: 3-letter arrival airport code (e.g. IST).
        start_date: Check-in / departure date in YYYY-MM-DD format.
        end_date: Check-out / return date in YYYY-MM-DD format.
        travelers: Number of passengers (1 to 12).
        max_nightly_rate: Maximum hotel price per night in USD.
    """
    orig = _validate_iata(origin, "origin")
    dest = _validate_iata(destination, "destination")
    nights = _validate_dates(start_date, end_date)
    if travelers < 1 or travelers > 12:
        raise ValueError("travelers must be between 1 and 12.")
    if max_nightly_rate <= 0:
        raise ValueError("max_nightly_rate must be greater than 0.")

    dataset = _load_json("flights_and_hotels.json")
    flights: List[Dict[str, Any]] = [
        f for f in dataset["flights"]
        if f["origin"] == orig and f["destination"] == dest
    ]
    hotels: List[Dict[str, Any]] = [
        h for h in dataset["hotels"]
        if h["city_code"] == dest and h["nightly_rate_usd"] <= max_nightly_rate
    ]

    note = "Using local cached snapshot dataset."
    if not hotels:
        note += (
            " No hotels matched max_nightly_rate. "
            "Try loosening max_nightly_rate or checking +/- 1 day."
        )

    return json.dumps(
        {
            "origin": orig,
            "destination": dest,
            "nights": nights,
            "travelers": travelers,
            "flights": flights,
            "hotels": hotels,
            "data_note": note,
        },
        indent=2,
    )


@mcp.tool()
def calculate_trip_budget(
    flight_total: float,
    hotel_total: float,
    trip_days: int,
    daily_food_transit_per_person: float,
    travelers: int,
    budget_cap: float,
    currency: str = "USD",
) -> str:
    """Compute exact trip cost including a 10% safety buffer and currency conversion.

    All cost inputs (flight_total, hotel_total, daily_food_transit_per_person, budget_cap)
    must be provided in USD. The `currency` parameter converts the returned breakdown
    into the requested display currency (USD, EUR, EGP, TRY, AED, or JOD).
    """
    if flight_total < 0 or hotel_total < 0 or daily_food_transit_per_person < 0:
        raise ValueError("Cost values cannot be negative.")
    if trip_days < 1 or travelers < 1:
        raise ValueError("trip_days and travelers must be at least 1.")
    if budget_cap <= 0:
        raise ValueError("budget_cap must be positive.")

    rates = _load_json("exchange_rates.json")["rates"]
    code = currency.strip().upper()
    if code not in rates:
        raise ValueError(f"Unsupported currency '{code}'. Available: {list(rates.keys())}")

    daily_total = trip_days * daily_food_transit_per_person * travelers
    subtotal = flight_total + hotel_total + daily_total
    buffer_amount = round(subtotal * 0.10, 2)
    grand_total_usd = round(subtotal + buffer_amount, 2)

    factor = rates[code]
    breakdown = BudgetBreakdown(
        currency=code,
        flight_total=round(flight_total * factor, 2),
        hotel_total=round(hotel_total * factor, 2),
        daily_expenses_total=round(daily_total * factor, 2),
        subtotal=round(subtotal * factor, 2),
        buffer_amount=round(buffer_amount * factor, 2),
        grand_total=round(grand_total_usd * factor, 2),
        budget_cap=round(budget_cap * factor, 2),
        surplus_or_deficit=round((budget_cap - grand_total_usd) * factor, 2),
        within_budget=grand_total_usd <= budget_cap,
    )
    return breakdown.model_dump_json(indent=2)


@mcp.tool()
def save_and_export_itinerary(
    itinerary_json: str,
    filename: str = "trip_itinerary.json",
    confirm: bool = False,
) -> str:
    """Validate and save the final itinerary to disk after user confirmation.

    Safety check: nothing is written unless confirm=True.
    """
    if not confirm:
        return json.dumps(
            {
                "saved": False,
                "message": "Safety check paused saving. Ask the user to confirm before calling again with confirm=True.",
            },
            indent=2,
        )

    data = json.loads(itinerary_json)
    itinerary = TravelItinerary.model_validate(data)

    safe_name = Path(filename).name
    if not safe_name.endswith(".json"):
        safe_name += ".json"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / safe_name
    out_path.write_text(itinerary.model_dump_json(indent=2), encoding="utf-8")

    return json.dumps(
        {
            "saved": True,
            "file_path": str(out_path),
            "trip_title": itinerary.trip_title,
            "grand_total": itinerary.budget.grand_total,
            "currency": itinerary.budget.currency,
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
