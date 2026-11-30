from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.utils import log


def movie_texts(data) -> list[str]:
    out = [""]
    for i in range(1, data.n_items):
        out.append(f"{data.titles[i]}. Genres: {', '.join(str(data.genre_str[i]).split('|'))}.")
    return out


class TfidfEncoder(nn.Module):
    kind = "tfidf"

    def __init__(self, texts: list[str], dim: int = 128, seed: int = 0):
        super().__init__()
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from scipy.sparse import hstack

        words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, sublinear_tf=True).fit_transform(texts)
        X = hstack([words, chars]).tocsr().astype(np.float32)
        dim = min(dim, X.shape[1] - 1, X.shape[0] - 1)
        svd = TruncatedSVD(dim, random_state=seed).fit(X)
        self.register_buffer("X", torch.tensor(X.toarray()))
        self.proj = nn.Linear(X.shape[1], dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.tensor(svd.components_, dtype=torch.float32))
        self.dim = dim

    def forward(self, items: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.X[items]), dim=-1)


class HFEncoder(nn.Module):
    kind = "hf"

    def __init__(self, texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2", max_length: int = 48, model=None, tokenizer=None):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = model or AutoModel.from_pretrained(model_name)
        self.texts, self.max_length = texts, max_length
        self.dim = self.model.config.hidden_size

    def forward(self, items: torch.Tensor) -> torch.Tensor:
        batch = self.tokenizer([self.texts[i] for i in items.tolist()], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(items.device)
        out = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return F.normalize(pooled, dim=-1)


def build_encoder(data, kind: str = "auto", model_name: str = "sentence-transformers/all-MiniLM-L6-v2", tfidf_dim: int = 128) -> nn.Module:
    texts = movie_texts(data)
    if kind in ("auto", "hf"):
        try:
            enc = HFEncoder(texts, model_name)
            log.info("Text encoder: %s (%d dims)", model_name, enc.dim)
            return enc
        except Exception as e:
            if kind == "hf":
                raise
            log.warning("Hugging Face model unavailable (%s) -> TF-IDF fallback encoder", type(e).__name__)
    enc = TfidfEncoder(texts, tfidf_dim)
    log.info("Text encoder: TF-IDF fallback (%d dims)", enc.dim)
    return enc


@torch.no_grad()
def encode_all(encoder: nn.Module, n_items: int, device, batch: int = 512) -> np.ndarray:
    encoder.eval()
    idx = torch.arange(n_items, device=device)
    out = torch.cat([encoder(chunk) for chunk in idx.split(batch)]).cpu().numpy()
    out[0] = 0.0
    return out.T.copy()
