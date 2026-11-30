import numpy as np
import torch

from recsys.generative.semantic_ids import SemanticIDs, Trie


def test_semantic_ids_are_unique_and_cover_cold_items(service):
    sids = service.generative.model.sids
    toks = [tuple(t) for t in sids.tokens[1:]]
    assert len(set(toks)) == len(toks)
    cold = service.data.cold_items[0]
    assert tuple(sids.tokens[cold]) in sids.lookup

def test_rebuild_from_saved_codes_is_identical(service):
    s1 = service.generative.model.sids
    s2 = SemanticIDs(None, s1.levels, s1.k, codes=s1.codes)
    assert np.array_equal(s1.tokens, s2.tokens) and s1.vocab_size == s2.vocab_size


def test_trie_only_allows_real_items():
    rng = np.random.default_rng(0)
    sids = SemanticIDs(rng.normal(size=(40, 8)), levels=2, k=4)
    trie = Trie(sids, [1, 2, 3])
    first = trie.allowed(())
    assert set(first) <= {int(sids.tokens[i][0]) for i in (1, 2, 3)}


def test_generation_returns_valid_unique_unwatched_items(service):
    hist = list(service.popular[:5])
    out = service.generative.generate([hist], 10)[0]
    items = [i for i, _ in out]
    assert len(items) == len(set(items)) and not set(items) & set(hist)
    assert all(1 <= i < service.data.n_items for i in items)
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True)


def test_generation_restricted_to_cold_items(service):
    g = service.generative
    out = g.generate([list(service.popular[:5])], 5, trie=g.trie_cold)[0]
    assert out and {i for i, _ in out} <= set(service.data.cold_items.tolist())


def test_training_reduces_loss(tiny_data):
    from recsys.generative.model import GenerativeRecommender, train_generative

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = GenerativeRecommender(SemanticIDs(rng.normal(size=(tiny_data.n_items, 8)), levels=2, k=8), d_model=32, n_heads=2, enc_layers=1, dec_layers=1, max_hist=20)
    hist = train_generative(m, tiny_data, epochs=3, batch_size=64, lr=3e-3, targets_per_user=10)
    assert hist[-1]["loss"] < hist[0]["loss"]


def test_api_generative_model(client, known_history):
    body = client.post("/recommend", json={"history": known_history, "k": 5, "model": "generative"}).json()
    assert body["model"] == "generative" and len(body["items"]) == 5
    assert all(it["because_you_watched"]["movie_id"] in known_history for it in body["items"])