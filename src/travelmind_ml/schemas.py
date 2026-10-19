from typing import Literal
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

Category = Literal[
    "museum", "art", "attraction", "viewpoint", "park", "history", "theatre", "market", "other"
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class TripProfile(StrictModel):
    city: str = Field(min_length=1)
    interests: list[str] = Field(min_length=1)
    avoid_tags: list[str] = Field(default_factory=list)
    budget_level: int = Field(ge=0, le=4)
    pace: Literal["relaxed", "balanced", "active"] | None = None
    free_text: str = ""

    @field_validator("interests", "avoid_tags")
    @classmethod
    def clean_values(cls, values):
        if any(not v.strip() for v in values):
            raise ValueError("Пустые интересы/теги недопустимы")
        return [v.strip() for v in values]


class POI(StrictModel):
    poi_id: str
    city: str
    name: str = Field(min_length=1)
    description: str = ""
    category: Category
    tags: list[str] = Field(default_factory=list)
    price_level: int | None = Field(default=None, ge=0, le=4)
    rating: float | None = Field(default=None, ge=0, le=5)
    freshness_score: float | None = Field(default=None, ge=0, le=1)
    popularity_proxy: float = Field(ge=0, le=1)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    visit_duration_min: int = Field(gt=0)
    opening_hours: str | None = None
    website: str | None = None


class ScoreBreakdown(StrictModel):
    semantic: float = Field(ge=0, le=1)
    category: float = Field(ge=0, le=1)
    budget: float = Field(ge=0, le=1)
    popularity: float = Field(ge=0, le=1)
    freshness: float = Field(ge=0, le=1)


class Recommendation(StrictModel):
    poi_id: str
    name: str
    score: float = Field(ge=0, le=1)
    rank: int = Field(ge=1)
    breakdown: ScoreBreakdown
    reasons: list[str]
    visit_duration_min: int


class RecommendRequest(StrictModel):
    profile: TripProfile
    top_k: int = Field(default=10, ge=1, le=50)


class RecommendResponse(StrictModel):
    recommendation_run_id: str
    model_version: str
    validation_status: str
    versions: dict[str, str]
    items: list[Recommendation]


class Event(StrictModel):
    event_id: str = Field(min_length=1)
    event_type: Literal[
        "recommendation_impression",
        "recommendation_open",
        "add_to_route",
        "exclude_recommendation",
        "replace_item",
        "visit_confirmed",
        "itinerary_item_created",
    ]
    timestamp: datetime
    anonymous_user_id: str = Field(pattern=r"^usr_[A-Za-z0-9_-]+$")
    trip_id: str = Field(min_length=1)
    recommendation_run_id: str = Field(min_length=1)
    poi_id: str = Field(min_length=1)
    rank: int = Field(ge=1)
    model_version: str = Field(min_length=1)
    itinerary_item_id: str | None = None

    @model_validator(mode="after")
    def validate_event(self):
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp requires timezone")
        if self.event_type in {"replace_item", "itinerary_item_created"} and not self.itinerary_item_id:
            raise ValueError("itinerary_item_id required")
        return self


class RoutePOI(StrictModel):
    poi_id: str = Field(min_length=1)
    utility: float = Field(ge=0, le=1)
    visit_duration_min: int = Field(gt=0)
    open_minute: int | None = Field(default=None, ge=0, le=1440)
    close_minute: int | None = Field(default=None, ge=0, le=1440)
    mandatory: bool = False


class RouteRequest(StrictModel):
    day_start_min: int = Field(ge=0, lt=1440)
    day_end_min: int = Field(gt=0, le=1440)
    pois: list[RoutePOI] = Field(max_length=50)
    travel_time_matrix_min: list[list[int]]

    @model_validator(mode="after")
    def matrix_and_time(self):
        n = len(self.pois) + 1
        matrix = self.travel_time_matrix_min
        if self.day_end_min <= self.day_start_min:
            raise ValueError("day_end_min must exceed day_start_min")
        if len({p.poi_id for p in self.pois}) != len(self.pois):
            raise ValueError("duplicate poi_id")
        if len(matrix) != n or any(len(row) != n for row in matrix):
            raise ValueError("matrix must be (N+1)x(N+1), depot index 0")
        if any(v < 0 for row in matrix for v in row) or any(matrix[i][i] != 0 for i in range(n)):
            raise ValueError("matrix must be non-negative with zero diagonal")
        if any(
            p.open_minute is not None and p.close_minute is not None and p.open_minute >= p.close_minute
            for p in self.pois
        ):
            raise ValueError("invalid opening window")
        return self
