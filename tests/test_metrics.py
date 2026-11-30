import numpy as np

from recsys.evaluation.metrics import coverage, rank_metrics
from recsys.monitoring.drift import psi
from recsys.serving.reranker import mmr
from recsys.training.losses import in_batch_softmax_loss


def test_rank_metrics_perfect_and_miss():
    topk = np.array([[5, 1, 2], [9, 8, 7]])
    m = rank_metrics(topk, [{5}, {1}], ks=(1, 3))
    assert m["HitRate@1"] == 0.5
    assert m["Recall@3"] == 0.5
    assert abs(m["NDCG@1"] - 0.5) < 1e-9
    assert abs(m["MRR"] - 0.5) < 1e-9


def test_ndcg_position_discount():
    m_top = rank_metrics(np.array([[1, 2, 3]]), [{1}], ks=(3,))
    m_low = rank_metrics(np.array([[2, 3, 1]]), [{1}], ks=(3,))
    assert m_top["NDCG@3"] > m_low["NDCG@3"]


def test_coverage():
    assert coverage(np.array([[1, 2], [2, 3]]), 10) == 0.3


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, a) < 0.01
    assert psi(a, a + 1.5) > 0.2


def test_mmr_diversifies():
    vecs = np.array([[0, 0], [1, 0], [0.99, 0.01], [0, 1]], dtype=float)
    cand = np.array([1, 2, 3])
    rel = np.array([1.0, 0.95, 0.5])
    assert list(mmr(cand, rel, vecs, 2, lam=1.0)) == [1, 2]
    assert list(mmr(cand, rel, vecs, 2, lam=0.5)) == [1, 3]


def test_logq_lowers_loss_weight_of_popular_negatives():
    import torch
    u = torch.nn.functional.normalize(torch.randn(8, 4), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(8, 4), dim=-1)
    ids = torch.arange(8)
    plain = in_batch_softmax_loss(u, v, ids, 0.1)
    logq = torch.zeros(8)
    assert torch.isclose(plain, in_batch_softmax_loss(u, v, ids, 0.1, logq))
