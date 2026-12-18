"""Pydantic v2 schemas for structured inputs and outputs across the agent."""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class PolicyCitation(BaseModel):
    """Stores a single RAG citation linked to a document and chunk ID."""
    document_name: str
    chunk_id: int
    summary: str


class DayPlan(BaseModel):
    """Represents one day in the final itinerary."""
    day_number: int = Field(..., ge=1)
    title: str
    activities: List[str]
    estimated_daily_cost: float = Field(..., ge=0)


class BudgetBreakdown(BaseModel):
    """Exact cost breakdown returned by calculate_trip_budget."""
    currency: str = "USD"
    flight_total: float = Field(..., ge=0)
    hotel_total: float = Field(..., ge=0)
    daily_expenses_total: float = Field(..., ge=0)
    subtotal: float = Field(..., ge=0)
    buffer_amount: float = Field(..., ge=0, description="10% safety buffer")
    grand_total: float = Field(..., ge=0)
    budget_cap: float = Field(..., ge=0)
    surplus_or_deficit: float = Field(..., description="Positive means under budget, negative means over budget")
    within_budget: bool


class TravelItinerary(BaseModel):
    """Validated final trip plan produced by the agent and saved to disk."""
    trip_title: str
    origin: str = Field(..., min_length=3, max_length=3, description="3-letter IATA airport code")
    destination: str = Field(..., min_length=3, max_length=3, description="3-letter IATA airport code")
    start_date: str
    end_date: str
    travelers: int = Field(..., ge=1, le=12)
    selected_flight: str
    selected_hotel: str
    budget: BudgetBreakdown
    days: List[DayPlan]
    citations: List[PolicyCitation] = Field(default_factory=list)

    @field_validator("origin", "destination")
    @classmethod
    def uppercase_iata(cls, value: str) -> str:
        clean = value.strip().upper()
        if not clean.isalpha() or len(clean) != 3:
            raise ValueError("Airport code must be a 3-letter IATA code like CAI or IST.")
        return clean
