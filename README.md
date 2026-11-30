# Movie Recommender: LLM-enhanced linear autoencoders + FastAPI

![tests](https://github.com/<your-username>/<your-repo>/actions/workflows/tests.yml/badge.svg)

A movie-streaming recommender on **MovieLens-1M**, served through a **FastAPI** API, tested with **pytest**,
and checked automatically by **GitHub Actions** on every commit.

It includes three families of 2025–2026 methods:
- **LLM-enhanced linear autoencoders** (E2L3AE, from the course papers): the main, fastest model
- **A generative recommender** (OneRec / TIGER style) that *writes* the next movie's Semantic ID
- **A reasoning recommender** (ThinkRec style): a small LLM that writes its reasoning, then picks a movie

The main model follows the research line of the course papers (T-Bank, RecSys/CIKM 2026):

```
EASE  ──►  L3AE  ──►  ScaL3AE idea  ──►  E2L3AE
(item-item   (+ LLM text      (no n×n semantic   (fine-tune the text
 matrix,      embeddings for    matrix: Woodbury   encoder end-to-end
 closed form) new/rare items)   factorisation)     on interaction data)
```

## How it works (short version)

1. Every movie gets a **text embedding** from a small language model (`all-MiniLM-L6-v2`) built from its
   title and genres.
2. The model learns one **item-item matrix W** (n × n). `W[i, j]` = "how much does watching movie *i*
   suggest movie *j*". It combines:
   - **who watched what** (collaborative, EASE closed form), and
   - **what the movies are about** (semantic, from the text embeddings), which helps new and rare movies.
3. In **E2L3AE**, the text encoder is then fine-tuned so that "similar text" moves closer to
   "watched by the same people".
4. To recommend: `scores = history_vector · W` → remove watched movies → safety filter → optional
   diversity re-ranking → top-k. That's one vector-matrix multiplication: **< 1 ms**.
5. Every result says **why** ("because you watched X").

Because scoring only needs the history, **any user works instantly**, including brand-new ones. No
per-user model is needed.

## What's implemented

| Family | Models |
|---|---|
| Heuristics (Part I) | popularity, popular in your genres, frequently watched together (+ safety filter), because-you-watched, recently viewed |
| Classic (Part I) | content-based TF-IDF, item-kNN, user-kNN, hybrid, BPR matrix factorisation |
| **Modern: linear autoencoders** | **EASE, L3AE, factorized L3AE (ScaL3AE idea), E2L3AE**, text-encoder-only (frozen vs tuned) |
| **Modern: generative** | Semantic IDs (residual k-means) + encoder-decoder Transformer + trie-constrained beam search |
| **Modern: reasoning LLM** | Qwen2.5-0.5B-Instruct + LoRA, fine-tuned on synthetic reasoning traces, re-ranks E2L3AE candidates |
| Older deep baselines | LightGCN (GNN), sequence Two-Tower (SASRec-style Transformer + text) |

All of them are evaluated with the same protocol (time-based split, Recall/NDCG/MRR, coverage,
novelty, popularity bias, cold start, fairness). The API serves the LAE models plus item-kNN and popularity.

---

## Quick start

```powershell
# Windows PowerShell. On Mac/Linux use: source .venv/bin/activate  and  export PYTHONPATH=src
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # for a GPU: pip install torch --index-url https://download.pytorch.org/whl/cu124
$env:PYTHONPATH="src"

python -m recsys.data.download --out data/raw                          # MovieLens-1M (~6 MB)
python scripts/run_all.py --config configs/default.yaml                 # train + evaluate -> artifacts/results.md
python scripts/run_reasoning.py                                         # reasoning LLM (GPU recommended, ~20-40 min)
python scripts/benchmark_latency.py                                     # API latency + scaling benchmark
python scripts/make_figures.py                                          # figures/ for the report

uvicorn recsys.serving.api:app --port 8000                              # start the API
```

Then open **http://localhost:8000/docs** for interactive documentation ("Try it out").

`run_all.py --skip-deep` skips the slow LightGCN/Two-Tower baselines, and `--skip-generative` skips the generative
model (the LAE models train in about a minute). `run_reasoning.py --base tiny` is an offline smoke test.

## Using the API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | status + loaded models |
| GET | `/models` | available recommenders and the default |
| GET | `/movies/search?q=toy` | find movie ids by title |
| GET | `/movies/{id}` | one movie |
| GET | `/movies/{id}/similar?k=10` | "more like this" |
| POST | `/recommend` | personalised top-k for a watch history (`model`: e2l3ae, l3ae, ease, generative, item_knn, popularity) |
| POST | `/recommend/reasoning` | the LLM writes its reasoning, then picks from 20 E2L3AE candidates (503 if not trained) |
| GET | `/metrics` | live monitoring: latency p50/p95/p99, coverage, new-item share, fallback rate |

```bash
curl -X POST localhost:8000/recommend -H "content-type: application/json" \
     -d '{"history": [1, 260, 1196, 2571], "k": 5, "model": "e2l3ae", "diversity": 0.2}'
```
(PowerShell: use `curl.exe`, or the `/docs` page.)

Request fields (validated by Pydantic):
- `history`: movie ids, oldest first (empty = new user)
- `k`: 1–100
- `model`: `e2l3ae` | `l3ae` | `ease` | `item_knn` | `popularity`
- `diversity`: 0–1
- `safe_mode`: bool
- `explain`: bool

The response lists the movies with `score`, `because_you_watched`, `is_new_item` and `timings`, plus
`unknown_movie_ids` and `fallback`. Invalid input returns **422**, unknown movies **404**. If a model
fails, the API serves popularity instead of an error (`fallback: true`).

Docker: `docker build -t movie-recsys . && docker run -p 8000:8000 movie-recsys` (after `run_all.py`).

## Tests and CI

```bash
python -m pytest -v
```

- `tests/test_api.py`: every endpoint and every model; cold-start users; unknown ids; 422/404
  handling; no re-recommending watched movies; no duplicates; sorted scores; safety filter; diversity;
  explanations; determinism; `/metrics`.
- `tests/test_lae.py`: the maths. EASE optimality (KKT condition), L3AE → EASE when λ_KD = 0,
  factorized = dense, Woodbury factors, zero diagonals, cold items scored through text, E2L3AE
  training changes the encoder, and the Hugging Face encoder path (with a tiny offline BERT).
- `tests/test_generative.py`: unique Semantic IDs (including new movies), rebuilding from saved codes, the
  trie only allows real items, generation is sorted/unique/unwatched, cold-only generation, loss goes down.
- `tests/test_reasoning.py`: prompts, traces end with the right letter, the target is always among the training
  candidates, only LoRA weights train, the endpoint works, 503 when the LLM is missing, validation.
- `tests/test_classic.py`, `test_metrics.py`, `test_models.py`: Part I methods, metrics, Two-Tower towers.

The tests build a **tiny synthetic dataset** and train small models (including a tiny offline LLM) in seconds, so CI needs no
dataset or model downloads. `.github/workflows/tests.yml` runs them on Python 3.10/3.11/3.12 on every
push and pull request, and uploads a JUnit report.

## Project structure

```
src/recsys/
  lae/           closed_form.py (EASE, L3AE, FactorizedL3AE) · e2l3ae.py · encoders.py · evaluate.py
  generative/    semantic_ids.py (residual k-means, trie) · model.py (encoder-decoder, beam search) · evaluate.py
  reasoning/     traces.py (prompts, synthetic reasoning) · model.py (LLM + LoRA, ranking) · evaluate.py
  serving/       service.py (all logic, no web code) · api.py (FastAPI) · schemas.py (Pydantic) · reranker.py (MMR)
  classic/       Part I: content-based, item/user-kNN, hybrid, heuristics, safety filter
  data/          download, preprocess (time split, cold-start holdout), synthetic data generator
  evaluation/    metrics, retrieval & cold-start evaluation, fairness
  models/ training/   older baselines: BPR, LightGCN, Two-Tower
  monitoring/    request logger, PSI drift, simulated A/B test
scripts/         run_all · run_reasoning · benchmark_latency · make_figures · make_synthetic_ml1m
tests/           pytest suite (+ conftest.py fixtures)
docs/            design_notes.md: matrix maths, scaling, personalisation problems, alternatives
.github/workflows/tests.yml
```

## Where the report numbers come from

| Report section | Source |
|---|---|
| All models compared | `artifacts/results.md` §1, `figures/01` |
| Ethics ("frequently watched together") | §1b |
| Cold start | §2, `figures/02`, `figures/04` |
| Deployed service quality + latency | §3, `figures/06`, `artifacts/latency.json` |
| Fairness | §4, `figures/05` |
| Business metrics (simulated A/B test) | §5 |
| Monitoring / drift | §6 |
| Big-matrix scaling | `figures/07`, `docs/design_notes.md` §2 |
| Reasoning LLM (direct vs thinking, example reasonings) | §7 (after `run_reasoning.py`) |
| Generative + reasoning: problems/solutions/drawbacks | `docs/design_notes.md` §7 |

> `docs/smoke_test_results_synthetic.md` shows the output format from **synthetic** data. Report numbers
> must come from the real MovieLens-1M run.

## Team and task split

| Member | Responsibility | Involvement |
|---|---|---|
| _name_ | models (LAE family), evaluation | _%_ |
| _name_ | API (FastAPI, Pydantic schemas), Docker | _%_ |
| _name_ | tests (pytest), GitHub Actions CI | _%_ |
| _name_ | report, research, figures | _%_ |

## References

Course papers:
- Skurikhin, Liakhnovich, Lashinin. *Scaling LLM-Enhanced Linear Autoencoders to Industrial-Size Catalogs (ScaL3AE)*. RecSys 2026.
- Kurdun, Liakhnovich, Pechatov, Lashinin. *E2L3AE: End-to-End Text Encoder Tuning for LLM-Enhanced Linear Autoencoders*. CIKM 2026.
- Babkin et al. *Perseus: Modular Personalization over Heterogeneous Event Sequences*. RecSys 2026.
- Milogradskii et al. *Scikit-Rank: Scikit-learn-Compatible Neural Ranking Models*. RecSys 2026.
- Zhang, Liu, Long. *HGCRS: Hypergraph-Enhanced Generative Conversational Recommender System*. arXiv 2605.21987.
- Sun. *A Position Paper on Recommender Systems in the Era of Autonomous Agents*. arXiv 2607.24822.

Newest methods (2023–2026): Deng et al., *OneRec* (Kuaishou, 2025) · Rajput et al., *TIGER: Recommender Systems with Generative
Retrieval* (NeurIPS 2023) · Yu et al., *ThinkRec: Thinking-based Recommendation via LLM* (WWW 2026) · *AgentDR* (WWW 2026) ·
Zhai et al., *HSTU* (ICML 2024) · Hu et al., *LoRA* (ICLR 2022).

Foundations: Steck, *EASE* (WWW 2019) · Spišák et al., *SANSA* (RecSys 2023) · Vančura et al., *ELSA* (RecSys 2022) ·
Vančura et al., *beeFormer* (RecSys 2024) · He et al., *LightGCN* (SIGIR 2020) · Kang & McAuley, *SASRec* (ICDM 2018) ·
Yi et al., *logQ correction* (RecSys 2019) · Sarwar et al., *item-based CF* (WWW 2001) · Carbonell & Goldstein, *MMR* (SIGIR 1998).
