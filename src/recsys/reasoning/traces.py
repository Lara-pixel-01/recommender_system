from __future__ import annotations

from collections import Counter

import numpy as np

LETTERS = [chr(ord("A") + i) for i in range(26)]


def movie_line(data, i: int) -> str:
    return f"{data.titles[i]} ({', '.join(str(data.genre_str[i]).split('|'))})"


def build_prompt(data, history: list[int], candidates: list[int], n_hist: int = 10) -> str:
    hist = history[-n_hist:]
    lines = ["You are a movie recommender. Think step by step about the user's taste, then pick one movie.", "Recently watched (oldest to newest):"]
    lines += [f"- {movie_line(data, i)}" for i in hist] or ["- (nothing yet)"]
    lines.append("Candidates:")
    lines += [f"{LETTERS[j]}. {movie_line(data, i)}" for j, i in enumerate(candidates)]
    lines.append("Reasoning:")
    return "\n".join(lines)


def _genres(data, i: int) -> list[str]:
    return [g for g in str(data.genre_str[i]).split("|") if g]


def build_reasoning(data, history: list[int], candidates: list[int], target: int, W: np.ndarray | None, n_hist: int = 10) -> str:
    hist = history[-n_hist:]
    letter = LETTERS[candidates.index(target)]
    parts = []
    if hist:
        cnt = Counter(g for i in hist for g in _genres(data, i))
        top = [g for g, _ in cnt.most_common(2)]
        n_top = sum(1 for i in hist if set(_genres(data, i)) & set(top))
        parts.append(f"The user mostly watches {' and '.join(top)} ({n_top} of their last {len(hist)} movies).")
        recent = Counter(g for i in hist[-3:] for g in _genres(data, i))
        new = [g for g, _ in recent.most_common() if g not in top]
        if new:
            parts.append(f"Recently they watched more {new[0]}.")
        parts.append(f"Their latest movie was {data.titles[hist[-1]]}.")
        tg = _genres(data, target)
        shared = [g for g in tg if g in cnt]
        reason = f"is {', '.join(shared)} like their favourites" if shared else "adds some variety to their list"
        if W is not None:
            j = int(np.argmax(W[hist, target]))
            reason += f" and is closest to {data.titles[hist[j]]}, which they watched"
        decades = Counter((data.year[i] // 10) * 10 for i in hist if data.year[i] > 0)
        if decades and data.year[target] > 0 and (data.year[target] // 10) * 10 == decades.most_common(1)[0][0]:
            reason += f", and it is from the {(data.year[target] // 10) * 10}s like most of their movies"
        parts.append(f"Candidate {letter}, {data.titles[target]}, {reason}.")
    else:
        parts.append(f"The user is new, so a widely liked movie is the safest choice: {data.titles[target]}.")
    return " ".join(parts) + f"\nAnswer: {letter}"


def candidate_list(scores: np.ndarray, history: list[int], n: int, target: int | None, rng: np.random.Generator, exclude: set | None = None) -> list[int]:
    s = scores.copy()
    s[0] = -np.inf
    s[list(set(history) | (exclude or set()))] = -np.inf
    cand = list(np.argsort(-s)[:n])
    if target is not None and target not in cand:
        cand[-1] = target
    rng.shuffle(cand)
    return [int(c) for c in cand]
