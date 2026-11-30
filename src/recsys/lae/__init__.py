"""LLM-enhanced linear autoencoders (EASE -> L3AE -> ScaL3AE idea -> E2L3AE)."""
from recsys.classic.models import history_matrix


class AsRecommender:
    """Adapter: any model with score_matrix(H) -> the common score(users, histories) interface."""

    def __init__(self, model, n_items: int, name: str | None = None):
        self.model, self.n_items = model, n_items
        self.name = name or model.name

    def score(self, users, histories):
        return self.model.score_matrix(history_matrix(histories, self.n_items, "binary"))
