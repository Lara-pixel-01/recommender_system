from __future__ import annotations
from pathlib import Path

import numpy as np

GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
WORDS = {
    "Action": ["Fury", "Strike", "Bullet", "Mission"], "Adventure": ["Quest", "Island", "Journey", "Treasure"],
    "Animation": ["Toon", "Little", "Magic", "Pals"], "Children's": ["Kids", "Puppy", "Family", "School"],
    "Comedy": ["Crazy", "Wedding", "Party", "Dumb"], "Crime": ["Heist", "Mob", "Cop", "Score"],
    "Documentary": ["Truth", "Story", "Life", "Earth"], "Drama": ["Heart", "Silence", "Rain", "Letters"],
    "Fantasy": ["Dragon", "Kingdom", "Wizard", "Ring"], "Film-Noir": ["Shadow", "Dame", "Night", "Smoke"],
    "Horror": ["Blood", "Haunting", "Scream", "Dead"], "Musical": ["Song", "Dance", "Broadway", "Melody"],
    "Mystery": ["Secret", "Clue", "Vanishing", "Riddle"], "Romance": ["Love", "Kiss", "Paris", "Forever"],
    "Sci-Fi": ["Galaxy", "Robot", "Alien", "Star"], "Thriller": ["Edge", "Trap", "Fear", "Target"],
    "War": ["Battle", "Soldier", "Front", "Glory"], "Western": ["Outlaw", "Saddle", "Frontier", "Gun"],
}


POP_W = 0.4


def main(out: str, n_users: int, n_items: int, mean_len: int, seed: int, verbose: bool = True) -> None:
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    G = len(GENRES)


    genre_pop = rng.dirichlet(np.ones(G) * 0.8)
    item_genres, lines = [], []
    pop = 1.0 / np.arange(1, n_items + 1) ** 0.9
    rng.shuffle(pop)
    for m in range(1, n_items + 1):
        k = rng.choice([1, 2, 3], p=[0.45, 0.4, 0.15])
        gs = rng.choice(G, size=k, replace=False, p=genre_pop)
        item_genres.append(gs)
        words = [rng.choice(WORDS[GENRES[g]]) for g in gs[:2]]
        title = f"{' '.join(words)} {rng.choice(['', 'II', 'Returns', 'Rising', 'Story'])}".strip()
        year = int(rng.integers(1930, 2001))
        lines.append(f"{m}::{title} ({year})::{'|'.join(GENRES[g] for g in gs)}")
    (out / "movies.dat").write_text("\n".join(lines) + "\n", encoding="latin-1")
    item_vec = np.zeros((n_items, G))
    for i, gs in enumerate(item_genres):
        item_vec[i, gs] = 1.0 / len(gs)


    ages, ulines = [1, 18, 25, 35, 45, 50, 56], []
    for u in range(1, n_users + 1):
        ulines.append(f"{u}::{rng.choice(['F', 'M'])}::{rng.choice(ages)}::{rng.integers(0, 21)}::{rng.integers(10000, 99999)}")
    (out / "users.dat").write_text("\n".join(ulines) + "\n", encoding="latin-1")


    rlines, t0 = [], 956_703_932
    for u in range(1, n_users + 1):
        taste = rng.dirichlet(np.ones(G) * 0.3)
        n = int(np.clip(rng.lognormal(np.log(mean_len), 0.6), 20, min(600, n_items // 2)))
        recent = np.zeros(G)
        seen, ts = set(), t0 + int(rng.integers(0, 10_000_000))
        for step in range(n):
            if step % 25 == 0:
                taste = 0.7 * taste + 0.3 * rng.dirichlet(np.ones(G) * 0.3)
            pref = 0.4 * taste + 0.6 * (recent / max(recent.sum(), 1e-9) if recent.sum() else taste)
            logits = 10.0 * item_vec @ pref + POP_W * np.log(pop * n_items)
            logits[list(seen)] = -np.inf
            p = np.exp(logits - logits.max())
            p /= p.sum()
            i = int(rng.choice(n_items, p=p))
            seen.add(i)
            match = item_vec[i] @ (taste / taste.max())
            rating = int(np.clip(round(2.2 + 3.0 * match + rng.normal(0, 0.8)), 1, 5))
            rlines.append(f"{u}::{i + 1}::{rating}::{ts}")
            recent = 0.6 * recent + item_vec[i]
            ts += int(rng.integers(30, 50_000))
    (out / "ratings.dat").write_text("\n".join(rlines) + "\n", encoding="latin-1")
    if verbose:
        print(f"Wrote synthetic ML-1M format to {out}: {n_users} users, {n_items} movies, {len(rlines)} ratings")


