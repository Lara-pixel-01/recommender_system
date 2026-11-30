import pytest

MODELS = ["e2l3ae", "l3ae", "ease", "generative", "item_knn", "popularity"]



def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_movies"] > 0
    assert set(MODELS) <= set(body["models"])


def test_models_endpoint_marks_one_default(client):
    models = client.get("/models").json()
    assert sum(m["default"] for m in models) == 1
    assert {m["name"] for m in models} == set(MODELS)


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    assert "/recommend" in client.get("/openapi.json").json()["paths"]


def test_get_movie_and_404(client, known_history):
    r = client.get(f"/movies/{known_history[0]}")
    assert r.status_code == 200 and r.json()["movie_id"] == known_history[0]
    assert client.get("/movies/999999999").status_code == 404


def test_search_finds_titles(client, service):
    word = service.data.titles[service.popular[0]].split()[0]
    hits = client.get("/movies/search", params={"q": word}).json()
    assert hits and all(word.lower() in h["title"].lower() for h in hits)


def test_search_requires_query(client):
    assert client.get("/movies/search").status_code == 422


@pytest.mark.parametrize("model", MODELS)
def test_recommend_every_model(client, known_history, model):
    r = client.post("/recommend", json={"history": known_history, "k": 5, "model": model})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == model and len(body["items"]) == 5
    assert [it["rank"] for it in body["items"]] == [1, 2, 3, 4, 5]


def test_never_recommends_watched_movies(client, known_history):
    items = client.post("/recommend", json={"history": known_history, "k": 20}).json()["items"]
    assert not set(known_history) & {it["movie_id"] for it in items}


def test_scores_sorted_without_diversity(client, known_history):
    items = client.post("/recommend", json={"history": known_history, "k": 10}).json()["items"]
    scores = [it["score"] for it in items]
    assert scores == sorted(scores, reverse=True)


def test_no_duplicates(client, known_history):
    ids = [it["movie_id"] for it in client.post("/recommend", json={"history": known_history, "k": 30}).json()["items"]]
    assert len(ids) == len(set(ids))


def test_explanations_point_to_history(client, known_history):
    items = client.post("/recommend", json={"history": known_history, "k": 5, "explain": True}).json()["items"]
    assert all(it["because_you_watched"]["movie_id"] in known_history for it in items)
    items = client.post("/recommend", json={"history": known_history, "k": 5, "explain": False}).json()["items"]
    assert all(it["because_you_watched"] is None for it in items)


def test_deterministic(client, known_history):
    req = {"history": known_history, "k": 10}
    assert client.post("/recommend", json=req).json()["items"] == client.post("/recommend", json=req).json()["items"]


def test_personalised_lists_differ(client, service):
    a = [int(service.data.item_raw[i]) for i in service.popular[:3]]
    b = [int(service.data.item_raw[i]) for i in service.popular[-3:]]
    ra = {it["movie_id"] for it in client.post("/recommend", json={"history": a, "k": 10}).json()["items"]}
    rb = {it["movie_id"] for it in client.post("/recommend", json={"history": b, "k": 10}).json()["items"]}
    assert ra != rb


def test_timings_reported(client, known_history):
    t = client.post("/recommend", json={"history": known_history}).json()["timings"]
    assert t["total_ms"] >= t["scoring_ms"] >= 0


def test_cold_start_user_gets_popular_movies(client, service):
    body = client.post("/recommend", json={"history": [], "k": 5}).json()
    assert body["cold_start_user"] is True and body["n_history"] == 0
    top_popular = {int(service.data.item_raw[i]) for i in service.popular[:20]}
    assert {it["movie_id"] for it in body["items"]} <= top_popular


def test_unknown_ids_are_reported_not_fatal(client, known_history):
    body = client.post("/recommend", json={"history": known_history + [987654321], "k": 5}).json()
    assert body["unknown_movie_ids"] == [987654321] and body["n_history"] == len(known_history)


def test_new_movies_can_be_recommended(client, service):
    cold = service.data.cold_items[0]
    scores = service.scores(list(service.popular[:20]), "e2l3ae")
    assert scores[cold] != 0.0
    assert service.scores(list(service.popular[:20]), "ease")[cold] == pytest.approx(0.0)


def test_safety_filter_blocks_adult_genres_after_kids_movie(client, service):
    kids = [i for i in range(1, service.data.n_items) if service.safety.kids_item[i]]
    if not kids:
        pytest.skip("no children's movie in the tiny dataset")
    hist = [int(service.data.item_raw[kids[0]])]
    items = client.post("/recommend", json={"history": hist, "k": 30, "safe_mode": True}).json()["items"]
    adult = {"Horror", "Thriller", "Film-Noir", "Crime", "War"}
    assert not any(adult & set(it["genres"]) for it in items)


def test_diversity_changes_the_list(client, known_history):
    plain = [it["movie_id"] for it in client.post("/recommend", json={"history": known_history, "k": 10}).json()["items"]]
    diverse = [it["movie_id"] for it in client.post("/recommend", json={"history": known_history, "k": 10, "diversity": 0.9}).json()["items"]]
    assert plain != diverse


@pytest.mark.parametrize("payload", [
    {"history": [1], "k": 0},
    {"history": [1], "k": 101},
    {"history": [1], "model": "not-a-model"},
    {"history": [1], "diversity": 1.5},
    {"history": "1,2,3"},
    {"history": ["abc"]},
])
def test_invalid_requests_rejected(client, payload):
    assert client.post("/recommend", json=payload).status_code == 422


def test_similar_movies(client, known_history):
    r = client.get(f"/movies/{known_history[0]}/similar", params={"k": 5})
    assert r.status_code == 200
    ids = [m["movie_id"] for m in r.json()]
    assert len(ids) == 5 and known_history[0] not in ids


def test_similar_unknown_movie_404(client):
    assert client.get("/movies/999999999/similar").status_code == 404


def test_metrics_after_traffic(client, known_history):
    for _ in range(3):
        client.post("/recommend", json={"history": known_history})
    m = client.get("/metrics").json()
    assert m["requests"] >= 3
    assert m["latency_ms"]["p50"] <= m["latency_ms"]["p99"]
    assert 0.0 <= m["fallback_rate"] <= 1.0
