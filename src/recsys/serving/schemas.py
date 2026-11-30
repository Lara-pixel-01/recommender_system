from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ModelName = Literal["e2l3ae", "l3ae", "ease", "generative", "item_knn", "popularity"]


class RecommendRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"history": [1, 260, 1196, 2571], "k": 10, "model": "e2l3ae"}})

    history: list[int] = Field(default_factory=list, max_length=2000, description="MovieLens movie ids the user watched, oldest first. Empty = new user.")
    k: int = Field(10, ge=1, le=100, description="How many movies to return")
    model: ModelName | None = Field(None, description="Which recommender to use (default: generative if trained, else e2l3ae)")
    diversity: float = Field(0.0, ge=0.0, le=1.0, description="0 = pure relevance, higher = more varied list (MMR)")
    safe_mode: bool = Field(True, description="Block adult genres right after a children's movie")
    explain: bool = Field(True, description="Add a 'because you watched' explanation to each item")


class BecauseYouWatched(BaseModel):
    movie_id: int
    title: str
    contribution: float


class Movie(BaseModel):
    movie_id: int
    title: str
    genres: list[str]
    popularity: int = Field(description="Number of training interactions")
    is_new_item: bool = Field(description="True if the movie was never seen in training (cold-start item)")


class RecommendedMovie(Movie):
    rank: int
    score: float
    because_you_watched: BecauseYouWatched | None = None


class Timings(BaseModel):
    scoring_ms: float
    filter_rerank_ms: float
    total_ms: float


class RecommendResponse(BaseModel):
    model: str
    items: list[RecommendedMovie]
    unknown_movie_ids: list[int] = Field(description="Ids in the history that are not in the catalogue (ignored)")
    n_history: int
    cold_start_user: bool
    fallback: bool = Field(description="True if the requested model failed and popularity was served instead")
    timings: Timings


class SimilarMovie(Movie):
    score: float


class ModelInfo(BaseModel):
    name: str
    description: str
    default: bool


class Health(BaseModel):
    status: Literal["ok"]
    n_movies: int
    models: list[str]
    reasoning_available: bool


class ReasoningRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"history": [1, 260, 1196, 2571], "k": 5, "think": True}})

    history: list[int] = Field(default_factory=list, max_length=2000, description="Movie ids watched, oldest first")
    k: int = Field(5, ge=1, le=20, description="How many of the 20 candidates to return")
    think: bool = Field(True, description="Let the LLM write its reasoning before answering (slower, explainable)")


class ReasonedMovie(Movie):
    rank: int
    probability: float = Field(description="LLM probability of choosing this candidate")


class ReasoningResponse(BaseModel):
    items: list[ReasonedMovie]
    reasoning: str = Field(description="What the LLM wrote before answering")
    candidates: list[int] = Field(description="The 20 movie ids proposed by E2L3AE (first stage)")
    unknown_movie_ids: list[int]
    n_history: int
    total_ms: float
