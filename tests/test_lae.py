import numpy as np
import pytest
import scipy.sparse as sp
import torch

from recsys.lae.closed_form import EASE, L3AE, FactorizedL3AE, ease_from_gram, semantic_factors, semantic_matrix
from recsys.lae.e2l3ae import E2L3AE, bridge_S, collaborative_B, nmse


@pytest.fixture()
def toy():
    rng = np.random.default_rng(0)
    X = sp.csr_matrix((rng.random((60, 25)) < 0.2).astype(np.float32))
    F = rng.normal(size=(8, 25))
    F /= np.linalg.norm(F, axis=0, keepdims=True)
    return X, F


def test_ease_zero_diagonal_and_optimality(toy):
    X, _ = toy
    G = (X.T @ X).toarray().astype(float)
    lam = 5.0
    B = ease_from_gram(G, lam)
    assert np.allclose(np.diag(B), 0)
    grad = (G + lam * np.eye(len(G))) @ B - G
    off = grad - np.diag(np.diag(grad))
    assert np.abs(off).max() < 1e-8


def test_l3ae_reduces_to_ease_when_kd_is_zero(toy):
    X, F = toy
    a = L3AE(lam_x=5.0, lam_kd=0.0, lam_f=1.0).fit(X, F).B
    b = EASE(5.0).fit(X).B
    assert np.allclose(a, b, atol=1e-5)


def test_factorized_l3ae_equals_dense(toy):
    X, F = toy
    dense = L3AE(5.0, 3.0, 1.0).fit(X, F).B
    fact = FactorizedL3AE(5.0, 3.0, 1.0).fit(X, F).B
    assert np.allclose(dense, fact, atol=1e-5)


def test_woodbury_semantic_factors_match_dense(toy):
    _, F = toy
    S = semantic_matrix(F, 2.0)
    d_s, C = semantic_factors(F, 2.0)
    S_rebuilt = np.diag(d_s) + F.T @ C
    np.fill_diagonal(S_rebuilt, 0.0)
    assert np.allclose(S, S_rebuilt, atol=1e-8)
    assert C.shape == (F.shape[0], F.shape[1])

def test_semantic_prior_scores_cold_items(toy):
    X, F = toy
    X = X.tolil()
    X[:, 7] = 0
    X = X.tocsr()
    x = sp.csr_matrix(np.asarray(X.sum(0) > 0, dtype=np.float32))
    assert np.allclose(EASE(5.0).fit(X).score_matrix(x)[0, 7], 0)
    assert abs(L3AE(5.0, 10.0, 1.0).fit(X, F).score_matrix(x)[0, 7]) > 1e-6


def test_e2l3ae_matrices_have_zero_diagonal(toy):
    X, F = toy
    G = (X.T @ X).toarray().astype(float)
    S_sem = semantic_matrix(F, 1.0)
    B = collaborative_B(G, S_sem, 5.0, 0.3)
    S = bridge_S(G, B, S_sem, 0.3, 1.0, 1.0)
    for M in (S_sem, B, S):
        assert np.allclose(np.diag(M), 0)


def test_nmse_is_scale_invariant():
    t = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    p = torch.tensor([[2.0, 0.0, 2.0], [0.0, 5.0, 0.0]])
    assert nmse(t, p).item() == pytest.approx(0.0, abs=1e-6)
    assert nmse(t, -p).item() > 1.0


def test_e2l3ae_trains_and_changes_encoder(tiny_data):
    from recsys.classic.models import interaction_matrix
    from recsys.lae.encoders import build_encoder

    X = interaction_matrix(tiny_data)
    enc = build_encoder(tiny_data, "tfidf", tfidf_dim=16)
    before = enc.proj.weight.detach().clone()
    m = E2L3AE(enc, lam_b=20.0, lam_s=5.0, alpha=0.3, epochs=2, T=1, lr=1e-2, user_batch=32).fit(X)
    assert all(np.isfinite(h["loss"]) for h in m.history)
    assert not torch.allclose(before, enc.proj.weight.detach())
    assert m.W.shape == (tiny_data.n_items, tiny_data.n_items)


def test_hf_encoder_code_path_offline(tiny_data, tmp_path):
    transformers = pytest.importorskip("transformers")
    from recsys.lae.encoders import HFEncoder, movie_texts

    texts = movie_texts(tiny_data)
    words = sorted({w for t in texts for w in t.lower().replace(".", " ").replace(",", " ").split()})
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words))
    tok = transformers.BertTokenizerFast(vocab_file=str(vocab))
    cfg = transformers.BertConfig(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)
    enc = HFEncoder(texts, model=transformers.BertModel(cfg), tokenizer=tok)
    out = enc(torch.tensor([1, 2, 3]))
    assert out.shape == (3, 16)
    assert torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-5)
    out.sum().backward()
    assert any(p.grad is not None for p in enc.model.parameters())
