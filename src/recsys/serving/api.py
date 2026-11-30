from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query

from recsys.monitoring.logger import RequestLogger
from recsys.serving.schemas import (Health, ModelInfo, Movie, ReasoningRequest, ReasoningResponse, RecommendRequest, RecommendResponse, SimilarMovie)
from recsys.serving.service import MODEL_DESCRIPTIONS, RecommenderService


def create_app(service: RecommenderService | None = None, artifacts_dir: str | None = None,
               log_path: str | None = None) -> FastAPI:
    service = service or RecommenderService.load(artifacts_dir or os.environ.get("RECSYS_ARTIFACTS", "artifacts"))
    logger = RequestLogger(log_path, service.data)
    app = FastAPI(title="Movie Recommender API", version="2.0", description="LLM-enhanced linear autoencoders (E2L3AE / L3AE / EASE) on MovieLens-1M.")
    app.state.service, app.state.logger = service, logger

    @app.get("/health", response_model=Health)
    def health():
        return {"status": "ok", "n_movies": service.data.n_items - 1, "models": service.models(), "reasoning_available": service.reasoner is not None}

    @app.get("/models", response_model=list[ModelInfo])
    def models():
        return [{"name": m, "description": MODEL_DESCRIPTIONS.get(m, m), "default": m == service.default_model} for m in service.models()]

    @app.get("/movies/search", response_model=list[Movie])
    def search(q: str = Query(..., min_length=1, max_length=100), limit: int = Query(10, ge=1, le=50)):
        return service.search(q, limit)

    @app.get("/movies/{movie_id}", response_model=Movie)
    def movie(movie_id: int):
        if movie_id not in service.data.item_index:
            raise HTTPException(404, f"movie {movie_id} not found")
        return service.info(service.data.item_index[movie_id])

    @app.get("/movies/{movie_id}/similar", response_model=list[SimilarMovie])
    def similar(movie_id: int, k: int = Query(10, ge=1, le=100), model: str | None = None):
        if movie_id not in service.data.item_index:
            raise HTTPException(404, f"movie {movie_id} not found")
        if model is not None and model not in service.W:
            raise HTTPException(422, f"model must be one of {list(service.W)} (similar-items needs an item-item model)")
        return service.similar(movie_id, k, model)

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest):
        model = req.model or service.default_model
        if model not in service.models():
            raise HTTPException(422, f"model must be one of {service.models()}")
        out = service.recommend(req.history, model, req.k, req.diversity, req.safe_mode, req.explain)
        logger.log(out, variant=model)
        out.pop("item_idx")
        return out

    @app.post("/recommend/reasoning", response_model=ReasoningResponse, responses={503: {"description": "reasoning model not trained/loaded"}})
    def recommend_reasoning(req: ReasoningRequest):
        if service.reasoner is None:
            raise HTTPException(503, "Reasoning model not available. Train it with scripts/run_reasoning.py.")
        return service.recommend_reasoning(req.history, req.k, req.think)

    @app.get("/metrics")
    def metrics():
        return logger.summary()

    return app

app = create_app() if os.environ.get("RECSYS_LAZY") != "1" and os.path.exists(
    os.path.join(os.environ.get("RECSYS_ARTIFACTS", "artifacts"), "lae_models.npz")) else None
