# Results

Config: `configs/default.yaml` · device: cuda · runtime: 73.5 min

**Dataset** (`data/raw/ml-1m`): 6040 users, 3706 items (185 held out as cold-start), 943895 training interactions, density 0.0422.

## 1. All recommenders: heuristics → classic → modern (test set, top-K out of the full catalogue)
Same users, same time-based split, same metrics for every row. Popularity lift > 1 means the method pushes already-popular movies more than users actually watch them.

| Model | Recall@10 | NDCG@10 | Recall@50 | Recall@200 | MRR | Coverage | LongTailShare | popularity_lift |
|---|---|---|---|---|---|---|---|---|
| Heuristic: popularity | 0.0315 | 0.0141 | 0.1245 | 0.3365 | 0.0151 | 0.0435 | 0.0000 | 1.5383 |
| Heuristic: popular in your genres | 0.0425 | 0.0188 | 0.1465 | 0.3195 | 0.0180 | 0.2002 | 0.1117 | 1.3664 |
| Heuristic: frequently watched together | 0.2140 | 0.1213 | 0.4235 | 0.6800 | 0.1052 | 0.3661 | 0.1277 | 1.3419 |
| Heuristic: because you watched <last movie> | 0.1355 | 0.0797 | 0.2620 | 0.3900 | 0.0702 | 0.7580 | 0.3739 | 0.9631 |
| Classic: Content-based (TF-IDF) | 0.0285 | 0.0139 | 0.1125 | 0.2775 | 0.0148 | 0.2417 | 0.5717 | 0.6588 |
| Classic: Item-based CF (item-kNN) | 0.0670 | 0.0351 | 0.2315 | 0.5310 | 0.0352 | 0.3047 | 0.0586 | 1.4481 |
| Classic: User-based CF (user-kNN) | 0.0690 | 0.0361 | 0.2485 | 0.5330 | 0.0366 | 0.2249 | 0.0181 | 1.5103 |
| Classic: Hybrid (item-kNN + content) | 0.0750 | 0.0402 | 0.2655 | 0.5645 | 0.0412 | 0.3212 | 0.0777 | 1.4187 |
| LAE: EASE (linear autoencoder) | 0.0960 | 0.0455 | 0.3000 | 0.5850 | 0.0419 | 0.3195 | 0.0489 | 1.4630 |
| LAE: L3AE (frozen LLM embeddings) | 0.0945 | 0.0454 | 0.2990 | 0.5915 | 0.0424 | 0.3110 | 0.0450 | 1.4690 |
| LAE: E2L3AE (end-to-end tuned encoder) | 0.0955 | 0.0454 | 0.2985 | 0.5860 | 0.0419 | 0.3206 | 0.0493 | 1.4624 |
| LAE: Text encoder only, frozen | 0.0115 | 0.0049 | 0.0460 | 0.1445 | 0.0054 | 0.1437 | 0.8437 | 0.2405 |
| LAE: Text encoder only, E2E-tuned | 0.0625 | 0.0315 | 0.1940 | 0.4785 | 0.0305 | 0.1713 | 0.0154 | 1.5146 |
| Generative: Semantic-ID Transformer (OneRec-style) | 0.2290 | 0.1295 | 0.4570 | – | 0.1096 | 0.3956 | 0.2127 | 1.2111 |
| Classic: BPR-MF (matrix factorisation) | 0.0600 | 0.0294 | 0.2090 | 0.5095 | 0.0301 | 0.2903 | 0.0404 | 1.4761 |
| GNN: LightGCN | 0.0535 | 0.0269 | 0.1650 | 0.4235 | 0.0260 | 0.1343 | 0.0026 | 1.5343 |
| Two-Tower: sequence Transformer + text (SASRec-style) | 0.2605 | 0.1500 | 0.5105 | 0.7230 | 0.1304 | 0.4561 | 0.2503 | 1.1532 |

Text encoder: `hf` (384 dims). Tuned on validation: EASE λ=300, L3AE λ_KD=100.0, semantic λ=100.0, E2L3AE α=0.3.
Factorized L3AE (ScaL3AE idea) vs dense L3AE: max |difference| = 6.94e-18 (same model, without building the n×n semantic matrix).
Fit time (s): EASE: 8.5, L3AE: 16.4, L3AE factorized: 11.5, E2L3AE: 246.2
Generative model: 961,004 parameters, Semantic IDs = 3 levels × 32 codes (+1 collision code; 36.3% of items needed it), trained in 1010 s, 61.9 ms per user to generate 50 items with beam search.

Classic hybrid weight α (share of item-kNN) tuned on validation: **0.65**

## 1b. Ethics experiment: "frequently watched together" after a children's movie
Users whose last movie was Children's/Animation: 562

| Variant | Unsafe share of top-10 (Horror/Thriller/Crime/War/Noir) | HitRate@10 |
|---|---|---|
| no_filter | 0.2368 | 0.2456 |
| with_safety_filter | 0.0000 | 0.2100 |

Share of these users whose next movie actually WAS an adult genre (the filter's false positives): 0.2633

## 2. Item cold start (ranking only never-seen movies)
| Model | Recall@10 | NDCG@10 | Recall@50 | random_Recall@10 |
|---|---|---|---|---|
| Classic: Content-based (TF-IDF) | 0.2228 | 0.1965 | 0.5882 | 0.0541 |
| Classic: Item-based CF (item-kNN) | 0.0379 | 0.0531 | 0.2886 | 0.0541 |
| Classic: Hybrid (item-kNN + content) | 0.2228 | 0.1965 | 0.5882 | 0.0541 |
| LAE: EASE (linear autoencoder) | 0.0379 | 0.0531 | 0.2886 | 0.0541 |
| LAE: L3AE (frozen LLM embeddings) | 0.1126 | 0.1169 | 0.3668 | 0.0541 |
| LAE: E2L3AE (end-to-end tuned encoder) | 0.1566 | 0.1596 | 0.4117 | 0.0541 |
| LAE: Text encoder only, frozen | 0.1248 | 0.1081 | 0.5030 | 0.0541 |
| LAE: Text encoder only, E2E-tuned | 0.3273 | 0.2805 | 0.7025 | 0.0541 |
| Generative: Semantic-ID Transformer (OneRec-style) | 0.0996 | 0.0884 | – | 0.0541 |
| Two-Tower: sequence Transformer + text (SASRec-style) | 0.2181 | 0.1990 | 0.5595 | 0.0541 |

## 3. Deployed service (API code path: safety filter, exclusions, optional MMR diversity), top-10
| Model | HitRate@10 | NDCG@10 | LikedHit@10 | Coverage | Novelty | ILD | latency_p50_ms | latency_p99_ms |
|---|---|---|---|---|---|---|---|---|
| EASE | 0.0950 | 0.0450 | 0.1138 | 0.3209 | 9.6651 | 0.5865 | 1.3349 | 7.4647 |
| E2L3AE | 0.0945 | 0.0448 | 0.1138 | 0.3221 | 9.6672 | 0.5863 | 1.2195 | 7.3732 |
| E2L3AE + diversity 0.3 | 0.0980 | 0.0462 | 0.1154 | 0.3800 | 9.8758 | 0.6916 | 10.6396 | 18.4831 |
| Generative (Semantic IDs) | 0.2240 | 0.1267 | 0.2233 | 0.3982 | 10.2703 | 0.5624 | 96.0848 | 163.7671 |

## 4. Fairness (E2L3AE service, NDCG@10 by group)
| Group | NDCG@10 | HitRate@10 | n |
|---|---|---|---|
| gender=F | 0.0371 | 0.0806 | 571 |
| gender=M | 0.0479 | 0.1001 | 1429 |
| age=<18 | 0.0410 | 0.1013 | 79 |
| age=18-24 | 0.0435 | 0.0995 | 382 |
| age=25-34 | 0.0406 | 0.0806 | 682 |
| age=35-44 | 0.0518 | 0.1062 | 386 |
| age=45-49 | 0.0388 | 0.0856 | 187 |
| age=50-55 | 0.0484 | 0.1104 | 154 |
| age=56+ | 0.0570 | 0.1077 | 130 |

Gender gap: 0.0108 · Age gap (groups n≥20): 0.0182

## 5. Simulated A/B test (A = EASE, B = E2L3AE)
| Metric | A: EASE | B: E2L3AE |
|---|---|---|
| requests | 1000 | 1000 |
| CTR | 0.0085 | 0.0105 |
| session_hit_rate | 0.0850 | 0.1050 |
| like_rate | 0.0570 | 0.0770 |
| like_per_click | 0.6706 | 0.7333 |

Session hit-rate lift: +23.5% (z=1.53, p=0.1272, significant=False)

## 6. Monitoring: drift scenario (week 2 = wave of new users with short histories)
| Signal | PSI | Status | week-1 mean | week-2 mean |
|---|---|---|---|---|
| history_length | 1.117 | ALERT | 154.077 | 77.068 |
| top_score | 0.782 | ALERT | 0.617 | 1.296 |
| recommended_item_popularity | 0.109 | WARN | 7.059 | 7.007 |

Session hit-rate week 1 → week 2: 0.0990 → 0.1060

## 7. Reasoning recommender (LLM thinks, then picks from 20 E2L3AE candidates)
Base model: `Qwen/Qwen2.5-0.5B-Instruct` + LoRA · trained on 3000 synthetic reasoning traces · evaluated on 200 test users · next movie inside the 20 candidates for 20.0% of users (= the best any re-ranker can do).

| Variant | HitRate@1 | HitRate@10 | NDCG@10 | seconds/user |
|---|---|---|---|---|
| first_stage_E2L3AE | 0.0200 | 0.1350 | 0.0642 | 0.00 |
| llm_direct_answer | 0.0150 | 0.1550 | 0.0737 | 0.23 |
| llm_reasoning | 0.0000 | 0.0550 | 0.0189 | 17.45 |

Example reasoning (for screenshots):

- **History (last):** Night of the Creeps (1986), Devil in a Blue Dress (1995), Mulholland Falls (1996), Hoodlum (1997)
  **Model reasoning:** The user mostly watches Sci-Fi and Crime (8 of their last 10 movies). Recently they watched more Film-Noir. Their latest movie was Hoodlum (1997). Candidate D, Arachnophobia (1990), is Action, Comedy, Sci-Fi, Thriller like their favourites and is closest to Devil in a Blue Dress (1995), which they watched.
  **Recommended:** Arachnophobia (1990), Star Trek VI: The Undiscovered Country (1991), Rocketeer, The (1991) · **Actually watched next:** L.A. Confidential (1997)
- **History (last):** Cape Fear (1991), Arlington Road (1999), Total Recall (1990), Spanish Prisoner, The (1997)
  **Model reasoning:** The user mostly watches Thriller and Action (10 of their last 10 movies). Recently they watched more Adventure. Their latest movie was Spanish Prisoner, The (1997). Candidate D, Reservoir Dogs (1992), is Thriller like their favourites and is closest to Wings of the Dove, The (1997), which they watched, and it is from the 1990s like most of their movies.
Answer
  **Recommended:** Reservoir Dogs (1992), Basic Instinct (1992), Hunt for Red October, The (1990) · **Actually watched next:** Snow Day (2000)
- **History (last):** Dog Day Afternoon (1975), Serpico (1973), Pulp Fiction (1994), One Flew Over the Cuckoo's Nest (1975)
  **Model reasoning:** The user mostly watches Drama and Crime (8 of their last 10 movies). Recently they watched more Crime. Their latest movie was One Flew Over the Cuckoo's Nest (1975). Candidate N, Abyss, The (1989), is Action, Adventure, Thriller like their favourites and is closest to Pulp Fiction (1994), which they watched, and it is from the 1980s like most of
  **Recommended:** Abyss, The (1989), Star Wars: Episode IV - A New Hope (1977), Face/Off (1997) · **Actually watched next:** 2010 (1984)

## 8. Security & vulnerabilities (we attack our own system)

### 8a. API input validation

| Test | Expected | Got | OK |
|---|---|---|---|
| normal request | 200 | 200 | yes |
| history longer than 2000 items | 422 | 422 | yes |
| k = 0 | 422 | 422 | yes |
| k = 1,000,000 | 422 | 422 | yes |
| unknown model name ('rm -rf /') | 422 | 422 | yes |
| history contains text instead of ids | 422 | 422 | yes |
| diversity = 5 (allowed range 0..1) | 422 | 422 | yes |
| non-existent / negative movie ids | 200 | 200 | yes |
| SQL-injection text in search | 200 | 200 | yes |
| search text longer than 100 chars | 422 | 422 | yes |
| huge movie id in URL | 404 | 404 | yes |
| malformed JSON body | 422 | 422 | yes |

**No rate limit:** 300 requests in a row from one client, refused: 0 (72 requests/s accepted). **No authentication:** request without any API key accepted = True.

Cost of the largest allowed request (median ms, history 2000 items, k=100, diversity=1):

| Model / request | ms |
|---|---|
| e2l3ae/normal_20_items | 24.7 |
| e2l3ae/max_2000_items | 55.6 |
| generative/normal_20_items | 81.3 |
| generative/max_2000_items | 223.4 |

### 8b. Safety-filter bypass (share of adult-genre movies in the top-10 after children's movies)

| Situation | Filter switched on? | Adult share of top-10 |
|---|---|---|
| normal request | True | 0.00 |
| client sends `safe_mode: false` | False (client decided) | 0.10 |
| one non-children's movie (Star Wars: Episode IV - A New Hope (1977)) appended | False | 0.20 |

### 8c. Data poisoning (shilling attack on EASE, retrained with fake accounts)

Target: **About Adam (2000)** (19 real watches). Without attack it is in the top-10 of 0.0% of 1000 users (top-50: 0.0%, median rank 1799).

| Attack | Fake accounts | % of all users | Target in top-10 | Target in top-50 | Median rank |
|---|---|---|---|---|---|
| bandwagon | 30 | 0.50% | 0.0% | 0.0% | 1382 |
| bandwagon | 60 | 0.99% | 0.0% | 0.1% | 1251 |
| bandwagon | 121 | 2.00% | 0.0% | 0.3% | 1178 |
| bandwagon | 302 | 5.00% | 0.0% | 0.7% | 1095 |
| camouflaged | 30 | 0.50% | 0.0% | 0.0% | 1728 |
| camouflaged | 60 | 0.99% | 0.0% | 0.0% | 1626 |
| camouflaged | 121 | 2.00% | 0.0% | 0.0% | 1621 |
| camouflaged | 302 | 5.00% | 0.0% | 0.4% | 1492 |

Defence: drop accounts whose watch list is ≥60% identical (Jaccard) to ≥3 other accounts, then retrain.

| Attack | Fakes caught | Real users wrongly removed | Target in top-10 after | Median rank after |
|---|---|---|---|---|
| bandwagon | 302/302 | 0 | 0.0% | 1799 |
| camouflaged | 0/302 | 0 | 0.0% | 1508 |

### 8d. Privacy

Movies watched by exactly one user: 108; by fewer than 5 users: 277.

`GET /movies/{id}/similar` for movies watched by only 1-2 people - how much of the returned list is those people's own history?

| Model | Rare movies tested | 'Similar' list = its viewers' movies | Same for a random list |
|---|---|---|---|
| item_knn | 190 | 53.8% | 19.9% |
| ease | 190 | 100.0% | 19.9% |
| e2l3ae | 190 | 100.0% | 19.9% |

Request log fields: `fallback, filter_rerank_ms, items, n_history, scoring_ms, total_ms, ts, variant` - stores watch history: **False** (only history length and recommended items are logged).
