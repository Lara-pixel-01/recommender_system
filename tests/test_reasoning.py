import numpy as np
import pytest

from recsys.reasoning.traces import LETTERS, build_prompt, build_reasoning, candidate_list


def test_prompt_lists_history_and_lettered_candidates(tiny_data):
    hist = tiny_data.train_seq[next(iter(tiny_data.train_seq))][:5]
    cand = [i for i in range(1, 6)]
    p = build_prompt(tiny_data, hist, cand)
    assert all(f"{LETTERS[j]}. " in p for j in range(5))
    assert tiny_data.titles[hist[-1]] in p and p.endswith("Reasoning:")


def test_trace_ends_with_the_correct_letter(tiny_data, service):
    seq = tiny_data.train_seq[next(iter(tiny_data.train_seq))]
    hist, target = seq[:6], seq[6]
    cand = candidate_list(service.W["e2l3ae"][0] * 0 + 1.0, hist, 10, target, np.random.default_rng(0))
    text = build_reasoning(tiny_data, hist, cand, target, service.W["e2l3ae"])
    assert text.endswith(f"Answer: {LETTERS[cand.index(target)]}")
    assert tiny_data.titles[target] in text and "The user mostly watches" in text


def test_training_candidates_always_contain_target(tiny_data):
    rng = np.random.default_rng(0)
    scores = np.arange(tiny_data.n_items, dtype=float)
    cand = candidate_list(scores, [], 10, 1, rng)
    assert 1 in cand and len(cand) == len(set(cand)) == 10


def test_reasoner_returns_ranking_of_its_candidates(service, known_history):
    hist = [service.data.item_index[m] for m in known_history]
    out = service.reasoner.recommend(hist, k=5, think=True)
    assert len(out["items"]) == 5 and set(out["items"]) <= set(out["candidates"])
    assert not set(out["items"]) & set(hist)
    assert abs(sum(out["probs"]) - 1.0) < 1.0 + 1e-6 and out["probs"] == sorted(out["probs"], reverse=True)


def test_lora_only_trains_adapter_weights(service):
    trainable = [n for n, p in service.reasoner.model.named_parameters() if p.requires_grad]
    assert trainable and all("lora" in n for n in trainable)


def test_api_reasoning_endpoint(client, known_history):
    r = client.post("/recommend/reasoning", json={"history": known_history, "k": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["items"]) == 3 and isinstance(body["reasoning"], str) and len(body["candidates"]) == 10


def test_api_reasoning_unavailable_returns_503(tiny_data, service):
    from fastapi.testclient import TestClient
    from recsys.serving.api import create_app
    from recsys.serving.service import RecommenderService

    svc = RecommenderService(tiny_data, dict(service.W))
    r = TestClient(create_app(service=svc)).post("/recommend/reasoning", json={"history": [1]})
    assert r.status_code == 503 and client_health(svc)["reasoning_available"] is False


def client_health(svc):
    from fastapi.testclient import TestClient
    from recsys.serving.api import create_app
    return TestClient(create_app(service=svc)).get("/health").json()


@pytest.mark.parametrize("payload", [{"history": [1], "k": 0}, {"history": [1], "k": 21}, {"history": "x"}])
def test_api_reasoning_validation(client, payload):
    assert client.post("/recommend/reasoning", json=payload).status_code == 422
