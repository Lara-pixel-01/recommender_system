from __future__ import annotations

import numpy as np

from recsys.data.preprocess import RecData
from recsys.utils import log


def item_texts(data: RecData) -> list[str]:
    texts = [""]
    for i in range(1, data.n_items):
        genres = ", ".join(str(data.genre_str[i]).split("|"))
        texts.append(f"{data.titles[i]}. Genres: {genres}.")
    return texts


def _sentence_transformer(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)


def _tfidf(texts: list[str], dim: int, seed: int) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    from scipy.sparse import hstack

    words = TfidfVectorizer(min_df=1, ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, sublinear_tf=True).fit_transform(texts)
    x = hstack([words, chars]).tocsr()
    dim = min(dim, x.shape[1] - 1)
    emb = TruncatedSVD(n_components=dim, random_state=seed).fit_transform(x)
    return normalize(emb).astype(np.float32)


def build_text_embeddings(data: RecData, encoder: str = "auto", st_model: str = "sentence-transformers/all-MiniLM-L6-v2", tfidf_dim: int = 64, seed: int = 42) -> tuple[np.ndarray, str]:
    texts = item_texts(data)
    if encoder in ("auto", "sentence-transformers"):
        try:
            emb = _sentence_transformer(texts, st_model)
            emb[0] = 0.0
            log.info("Text embeddings: %s (%d dims)", st_model, emb.shape[1])
            return emb, f"sentence-transformers:{st_model}"
        except Exception as e:
            if encoder == "sentence-transformers":
                raise
            log.warning("sentence-transformers unavailable (%s) -> using TF-IDF+SVD fallback", type(e).__name__)
    emb = _tfidf(texts, tfidf_dim, seed)
    emb[0] = 0.0
    log.info("Text embeddings: TF-IDF+SVD (%d dims)", emb.shape[1])
    return emb, "tfidf-svd"
