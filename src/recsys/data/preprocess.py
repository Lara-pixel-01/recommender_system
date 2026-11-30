from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.utils import log

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
AGE_BUCKETS = [1, 18, 25, 35, 45, 50, 56]
AGE_LABELS = ["<18", "18-24", "25-34", "35-44", "45-49", "50-55", "56+"]


@dataclass
class RecData:
    n_users: int
    n_items: int
    user_raw: np.ndarray
    item_raw: np.ndarray
    item_index: dict
    user_index: dict
    gender: np.ndarray
    age: np.ndarray
    occupation: np.ndarray
    titles: list
    genre_str: list
    genres: np.ndarray
    year: np.ndarray
    year_bucket: np.ndarray
    train_seq: dict
    train_rat: dict
    train_ts: dict
    val: dict
    test: dict
    cold_items: np.ndarray
    cold_test: dict
    item_pop: np.ndarray
    like_threshold: int = 4
    extra: dict = field(default_factory=dict)

    @property
    def warm_items(self) -> np.ndarray:
        mask = np.ones(self.n_items, dtype=bool)
        mask[0] = False
        mask[self.cold_items] = False
        return np.where(mask)[0]


def _read(path: Path, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="::", engine="python", names=names, encoding="latin-1")


def load_raw(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    if not (raw_dir / "ratings.dat").exists():
        raise FileNotFoundError(
            f"{raw_dir}/ratings.dat not found. Run `python -m recsys.data.download` "
            "or `python scripts/make_synthetic_ml1m.py` first."
        )
    ratings = _read(raw_dir / "ratings.dat", ["user", "item", "rating", "ts"])
    users = _read(raw_dir / "users.dat", ["user", "gender", "age", "occupation", "zip"])
    movies = _read(raw_dir / "movies.dat", ["item", "title", "genres"])
    return ratings, users, movies


def build(raw_dir: str | Path, cold_item_fraction: float = 0.05, min_user_interactions: int = 5, like_threshold: int = 4, seed: int = 42) -> RecData:
    rng = np.random.default_rng(seed)
    ratings, users, movies = load_raw(raw_dir)
    log.info("Raw: %d ratings, %d users, %d movies", len(ratings), len(users), len(movies))

    counts = ratings.groupby("user").size()
    ratings = ratings[ratings.user.isin(counts[counts >= min_user_interactions].index)]
    movies = movies[movies.item.isin(ratings.item.unique())].reset_index(drop=True)


    user_raw = np.concatenate([[0], np.sort(ratings.user.unique())])
    item_raw = np.concatenate([[0], movies.item.values])
    user_index = {int(u): i for i, u in enumerate(user_raw) if i > 0}
    item_index = {int(m): i for i, m in enumerate(item_raw) if i > 0}
    n_users, n_items = len(user_raw), len(item_raw)

    users = users.set_index("user")
    gender = np.zeros(n_users, dtype=np.int64)
    age = np.zeros(n_users, dtype=np.int64)
    occ = np.zeros(n_users, dtype=np.int64)
    for u, idx in user_index.items():
        if u in users.index:
            row = users.loc[u]
            gender[idx] = 1 if row["gender"] == "F" else 2
            age[idx] = AGE_BUCKETS.index(int(row["age"])) + 1 if int(row["age"]) in AGE_BUCKETS else 0
            occ[idx] = int(row["occupation"]) + 1


    titles, genre_str = [""], [""]
    genres = np.zeros((n_items, len(GENRES)), dtype=np.float32)
    year = np.zeros(n_items, dtype=np.int64)
    for raw_id, title, gstr in zip(movies["item"], movies["title"], movies["genres"]):
        idx = item_index[int(raw_id)]
        titles.append(title)
        genre_str.append(gstr)
        for g in str(gstr).split("|"):
            if g in GENRES:
                genres[idx, GENRES.index(g)] = 1.0
        m = re.search(r"\((\d{4})\)\s*$", str(title))
        year[idx] = int(m.group(1)) if m else 0
    decades = np.where(year > 0, (np.clip(year, 1919, 2009) - 1910) // 10, 0)
    year_bucket = decades.astype(np.int64)


    all_items = np.arange(1, n_items)
    n_cold = int(len(all_items) * cold_item_fraction)
    cold_items = np.sort(rng.choice(all_items, size=n_cold, replace=False))
    cold_set = set(cold_items.tolist())


    ratings = ratings.assign(u=ratings.user.map(user_index), i=ratings.item.map(item_index))
    ratings = ratings.sort_values(["u", "ts", "i"], kind="mergesort")
    train_seq, train_rat, train_ts, val, test, cold_test = {}, {}, {}, {}, {}, {}
    for u, grp in ratings.groupby("u", sort=False):
        items, rats, tss = grp.i.values, grp.rating.values, grp.ts.values
        is_cold = np.array([i in cold_set for i in items])
        if is_cold.any():
            cold_test[int(u)] = items[is_cold].tolist()
        items, rats, tss = items[~is_cold], rats[~is_cold], tss[~is_cold]
        if len(items) < 3:
            continue
        train_seq[int(u)] = items[:-2].tolist()
        train_rat[int(u)] = rats[:-2].tolist()
        train_ts[int(u)] = tss[:-2].tolist()
        val[int(u)] = (int(items[-2]), int(rats[-2]))
        test[int(u)] = (int(items[-1]), int(rats[-1]))
    cold_test = {u: v for u, v in cold_test.items() if u in train_seq}

    item_pop = np.zeros(n_items, dtype=np.int64)
    for seq in train_seq.values():
        np.add.at(item_pop, seq, 1)

    n_train = sum(len(s) for s in train_seq.values())
    log.info("Users kept: %d | items: %d (cold: %d) | train interactions: %d",
             len(train_seq), n_items - 1, n_cold, n_train)

    return RecData(
        n_users=n_users, n_items=n_items, user_raw=user_raw, item_raw=item_raw,
        item_index=item_index, user_index=user_index, gender=gender, age=age, occupation=occ,
        titles=titles, genre_str=genre_str, genres=genres, year=year, year_bucket=year_bucket,
        train_seq=train_seq, train_rat=train_rat, train_ts=train_ts, val=val, test=test,
        cold_items=cold_items, cold_test=cold_test, item_pop=item_pop, like_threshold=like_threshold,
    )


def eval_history(data: RecData, uid: int, split: str) -> list[int]:
    hist = list(data.train_seq[uid])
    if split == "test":
        hist.append(data.val[uid][0])
    return hist
