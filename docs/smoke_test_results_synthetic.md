> ⚠️ SYNTHETIC smoke-test data (src/recsys/data/synthetic.py), TF-IDF fallback encoder, and a TINY untrained LLM for section 7 (no Hugging Face access in the build environment). These numbers only show that everything runs and what the output looks like. Re-run on the real MovieLens-1M (MiniLM encoder, Qwen2.5-0.5B) for the report.

# Results

Config: `configs/fast.yaml` · device: cpu · runtime: 19.2 min

**Dataset** (`data/raw/ml-1m-synthetic`): 2000 users, 1500 items (75 held out as cold-start), 178432 training interactions, density 0.0595.

## 1. All recommenders: heuristics → classic → modern (test set, top-K out of the full catalogue)
Same users, same time-based split, same metrics for every row. Popularity lift > 1 means the method pushes already-popular movies more than users actually watch them.

| Model | Recall@10 | NDCG@10 | Recall@50 | Recall@200 | MRR | Coverage | LongTailShare | popularity_lift |
|---|---|---|---|---|---|---|---|---|
| Heuristic: popularity | 0.0750 | 0.0365 | 0.2675 | 0.6945 | 0.0374 | 0.0772 | 0.0000 | 1.4395 |
| Heuristic: popular in your genres | 0.0900 | 0.0451 | 0.3120 | 0.7540 | 0.0456 | 0.1600 | 0.0284 | 1.3987 |
| Heuristic: frequently watched together | 0.0960 | 0.0475 | 0.3180 | 0.7545 | 0.0465 | 0.3726 | 0.0636 | 1.3479 |
| Heuristic: because you watched <last movie> | 0.0680 | 0.0333 | 0.2080 | 0.4015 | 0.0313 | 0.9228 | 0.3160 | 0.9847 |
| Classic: Content-based (TF-IDF) | 0.0485 | 0.0208 | 0.2130 | 0.7160 | 0.0242 | 0.5544 | 0.1776 | 1.1839 |
| Classic: Item-based CF (item-kNN) | 0.0770 | 0.0379 | 0.2625 | 0.7000 | 0.0382 | 0.2611 | 0.0587 | 1.3549 |
| Classic: User-based CF (user-kNN) | 0.0760 | 0.0363 | 0.2715 | 0.7010 | 0.0368 | 0.2316 | 0.0580 | 1.3561 |
| Classic: Hybrid (item-kNN + content) | 0.0800 | 0.0404 | 0.2725 | 0.7175 | 0.0409 | 0.3298 | 0.0640 | 1.3474 |
| LAE: EASE (linear autoencoder) | 0.0825 | 0.0409 | 0.2885 | 0.7180 | 0.0415 | 0.1368 | 0.0109 | 1.4239 |
| LAE: L3AE (frozen LLM embeddings) | 0.0825 | 0.0421 | 0.2885 | 0.7240 | 0.0431 | 0.1565 | 0.0123 | 1.4218 |
| LAE: E2L3AE (end-to-end tuned encoder) | 0.0810 | 0.0405 | 0.2805 | 0.7165 | 0.0410 | 0.2084 | 0.0299 | 1.3964 |
| LAE: Text encoder only, frozen | 0.0410 | 0.0189 | 0.1825 | 0.5880 | 0.0217 | 0.6204 | 0.2580 | 1.0681 |
| LAE: Text encoder only, E2E-tuned | 0.0825 | 0.0410 | 0.2635 | 0.7015 | 0.0404 | 0.2372 | 0.0723 | 1.3353 |
| Generative: Semantic-ID Transformer (OneRec-style) | 0.1045 | 0.0512 | 0.3125 | – | 0.0438 | 0.1951 | 0.0605 | 1.3524 |
| Classic: BPR-MF (matrix factorisation) | 0.0760 | 0.0369 | 0.2705 | 0.7040 | 0.0377 | 0.2863 | 0.0527 | 1.3636 |
| GNN: LightGCN | 0.0805 | 0.0398 | 0.2825 | 0.7195 | 0.0405 | 0.1488 | 0.0145 | 1.4186 |
| Two-Tower: sequence Transformer + text (SASRec-style) | 0.0955 | 0.0472 | 0.3190 | 0.7635 | 0.0471 | 0.1446 | 0.0507 | 1.3666 |

Text encoder: `tfidf` (128 dims). Tuned on validation: EASE λ=30000, L3AE λ_KD=100000.0, semantic λ=1000.0, E2L3AE α=3.0.
Factorized L3AE (ScaL3AE idea) vs dense L3AE: max |difference| = 0.00e+00 (same model, without building the n×n semantic matrix).
Fit time (s): EASE: 0.4, L3AE: 0.7, L3AE factorized: 0.4, E2L3AE: 5.6
Generative model: 960,747 parameters, Semantic IDs = 3 levels × 32 codes (+1 collision code; 20.9% of items needed it), trained in 684 s, 50.1 ms per user to generate 50 items with beam search.

Classic hybrid weight α (share of item-kNN) tuned on validation: **0.5**

## 1b. Ethics experiment: "frequently watched together" after a children's movie
Users whose last movie was Children's/Animation: 8

| Variant | Unsafe share of top-10 (Horror/Thriller/Crime/War/Noir) | HitRate@10 |
|---|---|---|
| no_filter | 0.0375 | 0.0000 |
| with_safety_filter | 0.0000 | 0.0000 |

Share of these users whose next movie actually WAS an adult genre (the filter's false positives): 0.1250

## 2. Item cold start (ranking only never-seen movies)
| Model | Recall@10 | NDCG@10 | Recall@50 | random_Recall@10 |
|---|---|---|---|---|
| Classic: Content-based (TF-IDF) | 0.4563 | 0.3616 | 0.9456 | 0.1333 |
| Classic: Item-based CF (item-kNN) | 0.1043 | 0.0718 | 0.7505 | 0.1333 |
| Classic: Hybrid (item-kNN + content) | 0.4563 | 0.3616 | 0.9456 | 0.1333 |
| LAE: EASE (linear autoencoder) | 0.1043 | 0.0718 | 0.7505 | 0.1333 |
| LAE: L3AE (frozen LLM embeddings) | 0.4727 | 0.3884 | 0.9682 | 0.1333 |
| LAE: E2L3AE (end-to-end tuned encoder) | 0.4985 | 0.4118 | 0.9497 | 0.1333 |
| LAE: Text encoder only, frozen | 0.4850 | 0.3957 | 0.9668 | 0.1333 |
| LAE: Text encoder only, E2E-tuned | 0.5068 | 0.4144 | 0.9526 | 0.1333 |
| Generative: Semantic-ID Transformer (OneRec-style) | 0.3884 | 0.3063 | – | 0.1333 |
| Two-Tower: sequence Transformer + text (SASRec-style) | 0.4438 | 0.3609 | 0.8799 | 0.1333 |

## 3. Deployed service (API code path: safety filter, exclusions, optional MMR diversity), top-10
| Model | HitRate@10 | NDCG@10 | LikedHit@10 | Coverage | Novelty | ILD | latency_p50_ms | latency_p99_ms |
|---|---|---|---|---|---|---|---|---|
| EASE | 0.0825 | 0.0409 | 0.0767 | 0.1368 | 7.9769 | 0.1584 | 0.2106 | 0.5354 |
| E2L3AE | 0.0810 | 0.0405 | 0.0791 | 0.2084 | 8.0796 | 0.1593 | 0.2252 | 0.6415 |
| E2L3AE + diversity 0.3 | 0.0795 | 0.0398 | 0.0755 | 0.2098 | 8.0887 | 0.1905 | 0.5470 | 1.0128 |
| Generative (Semantic IDs) | 0.1045 | 0.0512 | 0.1019 | 0.1979 | 8.2226 | 0.1959 | 19.5237 | 35.2627 |

## 4. Fairness (E2L3AE service, NDCG@10 by group)
| Group | NDCG@10 | HitRate@10 | n |
|---|---|---|---|
| gender=F | 0.0391 | 0.0772 | 984 |
| gender=M | 0.0417 | 0.0846 | 1016 |
| age=<18 | 0.0378 | 0.0780 | 295 |
| age=18-24 | 0.0406 | 0.0683 | 278 |
| age=25-34 | 0.0290 | 0.0570 | 263 |
| age=35-44 | 0.0441 | 0.0887 | 293 |
| age=45-49 | 0.0404 | 0.0850 | 294 |
| age=50-55 | 0.0486 | 0.0986 | 294 |
| age=56+ | 0.0418 | 0.0883 | 283 |

Gender gap: 0.0026 · Age gap (groups n≥20): 0.0196

## 5. Simulated A/B test (A = EASE, B = E2L3AE)
| Metric | A: EASE | B: E2L3AE |
|---|---|---|
| requests | 1000 | 1000 |
| CTR | 0.0081 | 0.0083 |
| session_hit_rate | 0.0810 | 0.0830 |
| like_rate | 0.0280 | 0.0400 |
| like_per_click | 0.3457 | 0.4819 |

Session hit-rate lift: +2.5% (z=0.16, p=0.8705, significant=False)

## 6. Monitoring: drift scenario (week 2 = wave of new users with short histories)
| Signal | PSI | Status | week-1 mean | week-2 mean |
|---|---|---|---|---|
| history_length | 1.081 | ALERT | 92.507 | 47.082 |
| top_score | 0.769 | ALERT | 0.323 | 0.998 |
| recommended_item_popularity | 0.112 | WARN | 6.507 | 6.443 |

Session hit-rate week 1 → week 2: 0.0820 → 0.0710

## 7. Reasoning recommender (LLM thinks, then picks from 20 E2L3AE candidates)
Base model: `tiny` + LoRA · trained on 300 synthetic reasoning traces · evaluated on 30 test users · next movie inside the 20 candidates for 6.7% of users (= the best any re-ranker can do).

| Variant | HitRate@1 | HitRate@10 | NDCG@10 | seconds/user |
|---|---|---|---|---|
| first_stage_E2L3AE | 0.0000 | 0.0000 | 0.0000 | 0.00 |
| llm_direct_answer | 0.0000 | 0.0000 | 0.0000 | 0.01 |
| llm_reasoning | 0.0000 | 0.0000 | 0.0000 | 0.04 |

Example reasoning (for screenshots):

- **History (last):** Ring Rising (1970), Dragon Returns (1967), Kingdom Star II (1968), Dragon Riddle (1941)
  **Model reasoning:** Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning:
  **Recommended:** Dragon (1943), Dragon II (1971), Ring Rising (1934) · **Actually watched next:** Island Wizard Rising (1948)
- **History (last):** Kiss Kingdom Story (1996), Wizard II (1962), Wizard Returns (1945), Story Scream II (1979)
  **Model reasoning:** Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning:
  **Recommended:** Dragon II (1961), Ring (1970), Ring Rising (1995) · **Actually watched next:** Riddle II (1996)
- **History (last):** Wizard Returns (1935), Dragon (1934), Wizard Party Rising (1971), Ring (1954)
  **Model reasoning:** Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning: Reasoning:
  **Recommended:** Kingdom Returns (1952), Kingdom (1936), Dragon Rising (1991) · **Actually watched next:** Wizard II (1978)
