import torch

from recsys.models.two_tower import ItemTower, ProfileUserTower, SequenceUserTower

N_ITEMS, N_USERS, G = 50, 20, 18


def item_tower(text=True):
    genres = (torch.rand(N_ITEMS, G) > 0.8).float()
    years = torch.randint(0, 10, (N_ITEMS,))
    t = torch.randn(N_ITEMS, 16) if text else None
    return ItemTower(N_ITEMS, genres, years, t, dim=32)


def test_item_tower_normalised_and_cold_ids_ignored():
    it = item_tower()
    it.eval()
    v = it(torch.arange(N_ITEMS))
    assert v.shape == (N_ITEMS, 32)
    assert torch.allclose(v.norm(dim=-1)[1:], torch.ones(N_ITEMS - 1), atol=1e-5)
    it.set_cold_items([5])
    before = it(torch.tensor([5])).clone()
    with torch.no_grad():
        it.id_emb.weight[5] += 100.0
    assert torch.allclose(before, it(torch.tensor([5])))


def test_sequence_tower_causal():
    it = item_tower()
    st = SequenceUserTower(it, start_token=N_ITEMS, max_len=8, d_model=32, out_dim=32)
    st.eval()
    seq = torch.tensor([[N_ITEMS, 3, 4, 5, 0, 0, 0, 0]])
    demo = torch.zeros(1, 3, dtype=torch.long)
    out1 = st(seq, demo)
    seq2 = seq.clone()
    seq2[0, 3] = 9
    out2 = st(seq2, demo)
    assert torch.allclose(out1[0, :3], out2[0, :3], atol=1e-5)
    assert out1.shape == (1, 8, 32)


def test_sequence_tower_empty_history():
    it = item_tower()
    st = SequenceUserTower(it, start_token=N_ITEMS, max_len=8, d_model=32, out_dim=32)
    st.eval()
    seq = torch.tensor([[N_ITEMS] + [0] * 7])
    v = st.encode_last(seq, torch.zeros(1, 3, dtype=torch.long), torch.tensor([0]))
    assert torch.isfinite(v).all()


def test_profile_tower():
    pt = ProfileUserTower(N_USERS, 32)
    v = pt(torch.tensor([1, 2]), torch.zeros(2, 3, dtype=torch.long))
    assert v.shape == (2, 32)
