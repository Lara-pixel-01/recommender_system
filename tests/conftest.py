import os

import pytest

os.environ["RECSYS_LAZY"] = "1"


@pytest.fixture(scope="session")
def tiny_data(tmp_path_factory):
    from recsys.data.preprocess import build
    from recsys.data.synthetic import main as make_synthetic

    raw = tmp_path_factory.mktemp("ml-1m-tiny")
    make_synthetic(str(raw), n_users=150, n_items=120, mean_len=30, seed=3, verbose=False)
    return build(raw, cold_item_fraction=0.1, min_user_interactions=5, like_threshold=4, seed=0)


@pytest.fixture(scope="session")
def service(tiny_data):
    from recsys.serving.service import RecommenderService

    return RecommenderService.fit_quick(tiny_data, encoder_kind="tfidf", epochs=1)


@pytest.fixture(scope="session")
def client(service):
    from fastapi.testclient import TestClient

    from recsys.serving.api import create_app

    return TestClient(create_app(service=service))


@pytest.fixture()
def known_history(service):
    return [int(service.data.item_raw[i]) for i in service.popular[:3]]
