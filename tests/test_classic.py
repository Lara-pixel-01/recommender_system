import numpy as np

from recsys.classic.heuristics import CoWatched, SafetyFilter, recently_viewed
from recsys.classic.models import ContentBased, ItemKNN, UserKNN
from recsys.data.preprocess import GENRES, RecData


def tiny():
    n_items, n_users = 7, 5
    genres = np.zeros((n_items, len(GENRES)), dtype=np.float32)
    for i, g in {1: "Sci-Fi", 2: "Sci-Fi", 3: "Romance", 4: "Romance", 5: "Children's", 6: "Horror"}.items():
        genres[i, GENRES.index(g)] = 1
    seqs = {1: [1, 2, 1, 2], 2: [1, 2], 3: [3, 4], 4: [3, 4, 3], 5: [5, 6]}
    z = np.zeros(n_users + 1, dtype=np.int64)
    return RecData(n_users=n_users + 1, n_items=n_items, user_raw=z, item_raw=np.arange(n_items), item_index={}, user_index={},
                gender=z, age=z, occupation=z, titles=["", "Space A (1990)", "Space B (1991)", "Love A (1990)",
                "Love B (1992)", "Kids (1995)", "Scary (1980)"], genre_str=["", "Sci-Fi", "Sci-Fi", "Romance", "Romance",
                "Children's", "Horror"], genres=genres, year=np.zeros(n_items, dtype=np.int64),
                year_bucket=np.zeros(n_items, dtype=np.int64), train_seq=seqs, train_rat={u: [5] * len(s) for u, s in seqs.items()},
                train_ts={u: list(range(len(s))) for u, s in seqs.items()}, val={}, test={},
                cold_items=np.array([], dtype=np.int64), cold_test={}, item_pop=np.bincount(np.concatenate(list(seqs.values())), minlength=n_items))


def test_item_knn_finds_cowatched_item():
    d = tiny()
    s = ItemKNN(k=3, shrink=0).fit(d).score([0], [[1]])[0]
    assert np.argmax(s) == 2


def test_user_knn_ignores_self_and_uses_neighbours():
    d = tiny()
    s = UserKNN(k=1).fit(d).score([3], [[3]])[0]
    assert s[4] > 0 and s[1] == 0


def test_content_based_prefers_same_genre():
    d = tiny()
    s = ContentBased().fit(d).score([0], [[3]])[0]
    assert s[4] > s[1]


def test_safety_filter_blocks_adult_after_kids():
    d = tiny()
    cw = CoWatched().fit(d)
    raw = cw.score([0], [[5]])
    assert np.argmax(raw[0]) == 6
    safe = SafetyFilter(d).apply(raw, [[5]])
    assert not np.isfinite(safe[0, 6])


def test_recently_viewed_order():
    assert recently_viewed([1, 2, 1, 3], 3) == [3, 1, 2]
