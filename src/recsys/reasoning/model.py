from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from recsys.reasoning.traces import LETTERS, build_prompt, build_reasoning, candidate_list
from recsys.utils import log


def load_base(model_name: str, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    return model.to(device), tok


def tiny_base(texts: list[str], device, seed: int = 0):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    split = pre_tokenizers.WhitespaceSplit()
    words = sorted({w for t in texts for w, _ in split.pre_tokenize_str(t)} | set(LETTERS) | {"Answer:"})
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<eos>"] + words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).to(device), tok


def add_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    from peft import LoraConfig, get_peft_model

    return get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules="all-linear", task_type="CAUSAL_LM"))


class ReasoningRecommender:
    def __init__(self, model, tokenizer, data, W: np.ndarray, n_candidates: int = 20, n_hist: int = 10,
                 max_new_tokens: int = 96, device=None, seed: int = 0):
        assert n_candidates <= len(LETTERS)
        self.model, self.tok, self.data, self.W = model, tokenizer, data, W
        self.n_cand, self.n_hist, self.max_new = n_candidates, n_hist, max_new_tokens
        self.device = device or torch.device("cpu")
        self.rng = np.random.default_rng(seed)
        self.letter_ids = [self._letter_id(l) for l in LETTERS[:n_candidates]] if tokenizer is not None else []


    def _letter_id(self, letter: str) -> int:
        for variant in (" " + letter, letter):
            ids = self.tok.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] != self.tok.unk_token_id:
                return ids[0]
        return self.tok.encode(" " + letter, add_special_tokens=False)[-1]


    def first_stage(self, history: list[int]) -> np.ndarray:
        x = np.zeros(self.data.n_items, dtype=np.float32)
        x[list(set(history))] = 1.0
        return x @ self.W


    def make_examples(self, n_examples: int, positions_per_user: int = 2) -> list[tuple[str, str]]:
        users = list(self.data.train_seq)
        self.rng.shuffle(users)
        out = []
        for u in users:
            seq = self.data.train_seq[u]
            if len(seq) < 3:
                continue
            for t in self.rng.choice(np.arange(2, len(seq)), min(positions_per_user, len(seq) - 2), replace=False):
                hist, target = seq[:t], seq[t]
                cand = candidate_list(self.first_stage(hist), hist, self.n_cand, target, self.rng)
                out.append((build_prompt(self.data, hist, cand, self.n_hist),
                            " " + build_reasoning(self.data, hist, cand, target, self.W, self.n_hist)))
            if len(out) >= n_examples:
                break
        return out[:n_examples]


    def fit(self, examples: list[tuple[str, str]], epochs: int = 1, batch_size: int = 4, grad_accum: int = 4, lr: float = 2e-4, max_length: int = 768) -> list[dict]:
        model, tok = self.model, self.tok
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        steps = math.ceil(len(examples) / batch_size) * epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / max(steps / grad_accum, 1)))
        history, step = [], 0
        eos = tok.eos_token or ""
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(examples))
            tot, n = 0.0, 0
            for s in range(0, len(order), batch_size):
                batch = [examples[i] for i in order[s:s + batch_size]]
                ids, labels = [], []
                for prompt, target in batch:
                    p = tok.encode(prompt, add_special_tokens=False)
                    t = tok.encode(target + eos, add_special_tokens=False)
                    seq = (p + t)[-max_length:]
                    lab = ([-100] * len(p) + t)[-max_length:]
                    ids.append(seq)
                    labels.append(lab)
                L = max(map(len, ids))
                pad = tok.pad_token_id
                input_ids = torch.tensor([[pad] * (L - len(x)) + x for x in ids], device=self.device)
                lab = torch.tensor([[-100] * (L - len(x)) + x for x in labels], device=self.device)
                att = (torch.arange(L, device=self.device)[None, :] >= torch.tensor([L - len(x) for x in ids], device=self.device)[:, None]).long()
                loss = model(input_ids=input_ids, attention_mask=att, labels=lab).loss / grad_accum
                loss.backward()
                step += 1
                if step % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                tot += loss.item() * grad_accum
                n += 1
            history.append({"epoch": epoch, "loss": tot / max(n, 1)})
            log.info("[reasoning SFT] epoch %d loss %.4f", epoch, tot / max(n, 1))
        opt.zero_grad()
        return history



    @torch.no_grad()
    def recommend(self, history: list[int], k: int = 10, exclude: set | None = None, think: bool = True) -> dict:
        self.model.eval()
        fs = self.first_stage(history)
        cand = candidate_list(fs, history, self.n_cand, None, self.rng, exclude)
        prompt = build_prompt(self.data, history, cand, self.n_hist)
        ids = torch.tensor([self.tok.encode(prompt, add_special_tokens=False)], device=self.device)
        reasoning = ""
        if think:
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new,
                                    do_sample=False, use_cache=True, pad_token_id=self.tok.pad_token_id,
                                    eos_token_id=self.tok.eos_token_id)
            reasoning = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("Answer:")[0].strip()
        full = prompt + " " + reasoning + "\nAnswer:"
        ids = torch.tensor([self.tok.encode(full, add_special_tokens=False)], device=self.device)
        logits = self.model(input_ids=ids).logits[0, -1].float()
        probs = torch.softmax(logits[self.letter_ids[:len(cand)]], 0).cpu().numpy()
        order = np.argsort(-probs)
        return {"items": [cand[i] for i in order[:k]], "probs": [float(probs[i]) for i in order[:k]],
                "reasoning": reasoning, "candidates": cand,
                "first_stage_top": sorted(cand, key=lambda c: -fs[c])[:k]}



    def save(self, path: str | Path, base_name: str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path / "lora")
        self.tok.save_pretrained(path / "tokenizer")
        (path / "meta.json").write_text(json.dumps({"base_model": base_name, "n_candidates": self.n_cand, "n_hist": self.n_hist, "max_new_tokens": self.max_new}))


    @classmethod
    def load(cls, path: str | Path, data, W: np.ndarray, device=None) -> "ReasoningRecommender":
        from peft import PeftModel
        from transformers import AutoTokenizer

        path = Path(path)
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(path / "tokenizer")
        if meta["base_model"] == "tiny":
            raise RuntimeError("tiny models are only for tests/smoke runs and are not reloaded")
        base, _ = load_base(meta["base_model"], device)
        model = PeftModel.from_pretrained(base, path / "lora").to(device)
        return cls(model, tok, data, W, meta["n_candidates"], meta["n_hist"], meta["max_new_tokens"], device)
