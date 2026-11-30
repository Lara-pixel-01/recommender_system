# Design notes: why these models, what goes wrong, and what else exists

Use this as raw material for the report's research and discussion sections (II a, II b).

---

## 1. Why do recommenders use matrix multiplication at all?

Every modern recommender answers one question: *"for this user, how good is each of the n items?"*
That is n numbers, and matrix multiplication computes all of them at once.

| Model family | Score for every item | Shape of the work |
|---|---|---|
| Item-kNN, EASE, L3AE, E2L3AE (this project) | `scores = x · W` | history vector (1×n) times item-item matrix (n×n) |
| Matrix factorisation, Two-Tower, LightGCN | `scores = u · Vᵀ` | user vector (1×d) times item matrix (d×n) |
| Neural ranker (Wide & Deep, DCN) | one forward pass per (user, item) pair | only on a few hundred candidates |
| Generative / LLM recommenders | generate item IDs token by token | cost grows with the length of the ID, not with n |

**Why it's popular:** GPUs and BLAS libraries do matrix multiplications extremely fast. The item side
(`W` or `V`) can be computed once and reused, so a request costs only a single vector-matrix product
(**0.4 ms** in our API).

**Why a dot product isn't the whole story:**
- A single user vector `u` is one "average taste". Someone who likes horror *and* children's films gets a
  point in the middle that matches neither. Fixes: multi-interest models (several vectors per user),
  re-rankers with feature crosses (DCN, see Scikit-Rank), or item-item models like ours. With an
  item-item model, every watched movie votes on its own, so mixed tastes survive.
- A dot product is "linear": it can't express "A is good *only if* B was also watched". Neural rankers
  and sequence models (Transformers, see Perseus) add those non-linear interactions.

## 2. Why are *big* matrices a problem?

EASE and L3AE learn a dense **n × n** item-item matrix in closed form, which needs **one matrix inverse**.

| Catalogue size n | Memory of one n×n float32 matrix | Inverse time (measured, then n³ extrapolated) |
|---|---|---|
| 3,700 (MovieLens-1M) | 55 MB | ~3 s |
| 32,000 | 3.9 GB | ~30 min |
| 100,000 | 37 GB | ~1 day |
| 1,000,000 (big e-commerce) | 3.7 TB | ~years (impossible) |

(See `figures/07_scaling_dense_vs_factored.png` and `artifacts/latency.json`.)

So the method that is best on small catalogues becomes impossible on big ones. This is exactly the
problem the course papers attack:

| Solution | Idea | Drawback |
|---|---|---|
| **SANSA** | keep only the important entries: a *sparse* approximate inverse | approximation error; sparsity must be tuned |
| **ELSA** | force the matrix to be *low-rank*: W ≈ A·Aᵀ with A n×d | loses fine-grained item-item detail |
| **ScaL3AE** (course paper) | factor the semantic matrix by the **Woodbury identity**, `S = Diag(d) + Fᵀ C`, where C is only d×n, and use SANSA for the collaborative part | more complex maths; still approximate in the collaborative part |
| Our `FactorizedL3AE` | implements the Woodbury half of ScaL3AE: S is never built as n×n (memory O(dn)); gives **exactly** the same model as dense L3AE (difference 0.0) | the collaborative inverse is still dense (no SANSA), so this only works up to tens of thousands of items |
| Two-Tower + ANN index | never build item-item at all; vectors + approximate nearest-neighbour search | loses the strong item-item signal; ANN trades recall for speed |
| Embedding hashing (TikTok Monolith) | many IDs share table rows | collisions between unrelated items |
| Semantic IDs (generative recommenders) | items are short code sequences shared across items | step-by-step generation is slower; can invent invalid IDs (needs a trie) |

## 3. Why LLM text embeddings? (L3AE)

Collaborative filtering only knows *who watched what*. A movie nobody has watched yet (a **cold item**) has
an empty column, so EASE gives it a score of exactly 0 forever. Rare (long-tail) movies get poorly-estimated
columns.

L3AE fixes this by building a second item-item matrix `S` from text embeddings, and pulling the
collaborative matrix towards it. New and rare movies then get sensible scores from their description.
In our results, cold-start Recall@10 goes from **0.10 (EASE, ≈ random)** to **0.45 (L3AE)**.

Drawbacks:
- "Similar text" is not "similar taste": two films whose titles contain "Returns" are close in text
  but unrelated in taste. → **E2L3AE** fine-tunes the encoder on interaction data (below).
- Text quality matters. MovieLens only has a title and genres; real services have plots, cast and
  reviews, which would help much more.
- One more model to run (the text encoder) and more hyperparameters (λ_KD, λ_F).

## 4. Why fine-tune the encoder end to end? (E2L3AE)

A general text model has learned *language* similarity, not *consumption* similarity. E2L3AE alternates:
1. closed-form updates of three matrices (semantic `S_sem`, collaborative `B`, bridge `S`), and
2. gradient steps on the encoder, so that `Fᵀ F` reconstructs real co-watching (NMSE loss) and agrees
   with the bridge matrix (alignment loss).

Result in our run: the **text encoder alone** goes from Recall@10 **0.041 → 0.081** (about 2×), and gets
the best cold-start score of all models. The paper reports a +129% gain for its small encoder.

Drawbacks: GPU training time; the encoder can over-fit popular co-watching patterns and lose some of its
general language knowledge; there are more hyperparameters (learning rate, γ, how often to recompute T).

## 5. Personalisation problems (and what we do about them)

| Problem | What it looks like | Our mitigation | Drawback of the mitigation |
|---|---|---|---|
| **Cold-start user** | empty history | popular movies until the first interaction; after that, LAE needs no user embedding, so even 1 watched movie gives personal results instantly (no survey, no questions to the user) | first recommendations are generic; personalization only starts after the user watches something. (An onboarding survey would personalize sooner but adds friction and can increase early churn, so we deliberately avoid it) |
| **Cold-start item** | new movie, no clicks | text-based scores (L3AE/E2L3AE) | text can be misleading or missing |
| **Popularity bias** | the rich get richer | measure popularity lift; MMR diversity; coverage tracked in `/metrics` | less "safe" lists; slight accuracy loss |
| **Filter bubble** | always the same genre | `diversity` parameter (MMR) | users who *want* more of the same get less of it |
| **Shared accounts** | parent + child on one profile | item-item scoring keeps several tastes; safety filter after children's content | can block content the adult wanted (false positives, measured in §1b) |
| **Short- vs long-term taste** | binge on one genre this week | LAE uses the whole history equally; sequence models (Two-Tower/SASRec, Perseus) weight recent items more | sequence models are slower and harder to serve |
| **Explainability** | "why am I seeing this?" | every API result has `because_you_watched` (the history movie with the biggest weight W[i, j]) | explanation of a linear model only; deep models need other tools |
| **Privacy** | histories are sensitive | the API takes a history per request and stores no profiles; logs keep item IDs only | no server-side history = the client must send it each time |
| **Fairness** | quality differs by group | NDCG by gender and age in `results.md` §4 | fixing gaps can lower overall accuracy |

## 6. What else exists (and why we didn't pick it as the main model)

| Approach | Example | Why not the main model here |
|---|---|---|
| Two-Tower + ANN | YouTube 2016/2019 | kept as a baseline row; "older modern" per the course; weaker item-item signal |
| Sequential Transformers | SASRec, BERT4Rec, **Perseus** (course paper) | strong for time-ordered data; heavier to train and serve; Two-Tower baseline already covers this |
| GNNs | NGCF, LightGCN, SGL | baseline row; transductive (no new users or items without retraining) |
| Neural tabular rankers | DCN-v2 / **Scikit-Rank** (course paper) | a *second stage* ranker; useful when there are many features (prices, context) that MovieLens lacks |
| Generative / LLM recommenders | TIGER, HSTU, PLUM, HGCRS | need large GPUs and (for conversation) dialogue data; long-term direction |
| Agent-mediated recommendation | Sun 2026 position paper | users' AI agents query many platforms, so offline metrics on static datasets (like ours) may not reflect reality |

---

## 7. The two newest additions: generative and reasoning recommenders

### 7a. Generative recommender (OneRec / TIGER style), `src/recsys/generative/`

**Idea in plain words:** instead of giving every movie a score, the model **writes** the ID of the next movie,
the way ChatGPT writes the next word.

1. **Semantic IDs.** Each movie gets a short code such as `(12, 7, 30, 0)`, made by residual k-means on its
   E2L3AE text embedding. Similar movies share the first numbers, and new movies get a code from their text.
2. **Encoder-decoder Transformer.** The encoder reads the last 50 movies (each one = the sum of its code
   embeddings). The decoder writes the next movie's code, one number at a time.
3. **Beam search + trie.** Keep the 50 most likely partial codes at each step, and only allow codes that
   belong to real movies (the trie). The result is directly the final ranked list, with no separate ranker,
   which is the OneRec idea.

| Problem | Solution | Drawback |
|---|---|---|
| The model could "invent" movies that don't exist | trie-constrained decoding | the trie must be rebuilt whenever the catalogue changes |
| Several movies get the same code (collisions) | an extra 4th code that numbers them | that last code carries no meaning; more codes per level → fewer collisions but a harder task |
| Generating is slower than one matrix multiplication | small beam, batching, smaller model | quality drops with a smaller beam (47 ms/user here on CPU vs < 1 ms for E2L3AE) |
| New items | IDs come from text, so they can be generated without any clicks | they share codes with old items, so the model can confuse them |
| No "why" | — | harder to explain than "because you watched X" |

### 7b. Reasoning recommender (ThinkRec style), `src/recsys/reasoning/`

**Idea in plain words:** a small LLM (Qwen2.5-0.5B-Instruct) **thinks out loud** before choosing.

1. E2L3AE proposes 20 candidates (fast first stage, as in AgentDR: the LLM uses a recommender as a tool
   instead of searching the whole catalogue).
2. The LLM writes a short reasoning: the user's main genres, their recent shift, their latest movie, and why a
   candidate fits.
3. After `Answer:`, the probability the LLM gives to each candidate letter is the final ranking, and the
   reasoning text is the explanation.
4. **Training:** LoRA fine-tuning (about 1% of the weights) on **synthetic reasoning traces** built from the
   data (genre statistics + E2L3AE "closest to" links). ThinkRec also uses synthetic traces; they create them
   with a big LLM.

| Problem | Solution | Drawback |
|---|---|---|
| LLMs hallucinate items | they can only pick from the 20 real candidates | can never do better than the first stage's top-20 (the `next_movie_in_candidates` ceiling in results §7) |
| LLMs are slow (seconds per user) | only re-rank 20 items; `think=False` mode skips the reasoning | still ~100× slower than E2L3AE; in production you'd use it for explanations or high-value moments, not every request |
| No reasoning data exists | template traces built from the data | the model learns our templates, not real human reasoning; quality is limited by the templates |
| The LLM may prefer letter "A" (position bias) | candidates are shuffled during training and inference | ranking has some randomness from the shuffle |
| Fits in 6 GB? | 0.5B model, LoRA, bf16, gradient checkpointing, batch 2 | small models reason poorly compared to 7B+ models |
| Does the *thinking* help? | results §7 compares "direct answer" vs "reasoning first" with the same fine-tuned model | — that's an open question in the literature, so report what you measure honestly |
