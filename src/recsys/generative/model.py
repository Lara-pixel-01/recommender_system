from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.generative.semantic_ids import SemanticIDs, Trie


class GenerativeRecommender(nn.Module):
    def __init__(self, sids: SemanticIDs, d_model: int = 128, n_heads: int = 4, enc_layers: int = 2,
                 dec_layers: int = 2, max_hist: int = 50, dropout: float = 0.1):
        super().__init__()
        self.sids, self.max_hist, self.L = sids, max_hist, sids.length
        self.register_buffer("item_tokens", torch.as_tensor(sids.tokens, dtype=torch.long))
        self.tok = nn.Embedding(sids.vocab_size, d_model, padding_idx=0)
        self.hist_pos = nn.Embedding(max_hist, d_model)
        self.dec_pos = nn.Embedding(self.L + 1, d_model)
        self.transformer = nn.Transformer(d_model, n_heads, enc_layers, dec_layers, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, sids.vocab_size)
        mask = torch.full((self.L, sids.vocab_size), float("-inf"))
        for l in range(self.L):
            mask[l, torch.as_tensor(sids.level_tokens(l))] = 0.0
        self.register_buffer("level_mask", mask)
        self.register_buffer("causal", torch.triu(torch.ones(self.L, self.L, dtype=torch.bool), 1))


    def encode(self, hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.tok(self.item_tokens[hist]).sum(2)
        pos = torch.arange(hist.shape[1], device=hist.device)
        pad = hist == 0
        pad[:, -1] = False
        mem = self.transformer.encoder(e + self.hist_pos(pos), src_key_padding_mask=pad)
        return mem, pad



    def decode_logits(self, mem, pad, prefix: torch.Tensor) -> torch.Tensor:
        t = prefix.shape[1]
        x = self.tok(prefix) + self.dec_pos(torch.arange(t, device=prefix.device))
        h = self.transformer.decoder(x, mem, tgt_mask=self.causal[:t, :t], memory_key_padding_mask=pad)
        logits = self.out(h[:, -1]) + self.level_mask[t - 1]
        return F.log_softmax(logits, -1)

    def loss(self, hist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mem, pad = self.encode(hist)
        tgt = self.item_tokens[target]
        bos = torch.ones(len(target), 1, dtype=torch.long, device=target.device)
        dec_in = torch.cat([bos, tgt[:, :-1]], 1)
        x = self.tok(dec_in) + self.dec_pos(torch.arange(self.L, device=target.device))
        h = self.transformer.decoder(x, mem, tgt_mask=self.causal, memory_key_padding_mask=pad)
        logits = self.out(h) + self.level_mask.unsqueeze(0)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))



    @torch.no_grad()
    def generate(self, hist: torch.Tensor, trie: Trie, beam: int = 50) -> list[list[tuple[int, float]]]:
        self.eval()
        B = hist.shape[0]
        mem, pad = self.encode(hist)
        beams = [[((1,), 0.0)] for _ in range(B)]
        for step in range(self.L):
            flat = [(b, p, s) for b in range(B) for p, s in beams[b]]
            prefix = torch.tensor([p for _, p, _ in flat], device=hist.device)
            idx = torch.tensor([b for b, _, _ in flat], device=hist.device)
            logp = self.decode_logits(mem[idx], pad[idx], prefix).cpu().numpy()
            new = [[] for _ in range(B)]
            for row, (b, p, s) in enumerate(flat):
                for tok in trie.allowed(tuple(p[1:])):
                    new[b].append((p + (tok,), s + float(logp[row, tok])))
            beams = [sorted(c, key=lambda x: -x[1])[:beam] for c in new]
        return [[(trie.items[tuple(p[1:])], s) for p, s in bm] for bm in beams]


def left_pad(hist: list[int], length: int) -> list[int]:
    hist = list(hist)[-length:]
    return [0] * (length - len(hist)) + hist


def train_generative(model: GenerativeRecommender, data, epochs: int = 10, batch_size: int = 256, lr: float = 1e-3, targets_per_user: int = 20, device=None, seed: int = 0, log_fn=None) -> list[dict]:
    device = device or torch.device("cpu")
    model.to(device)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(sum(min(len(s) - 1, targets_per_user) for s in data.train_seq.values()) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(total_steps, 1), pct_start=0.1)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        samples = []
        for u, seq in data.train_seq.items():
            pos = np.arange(1, len(seq))
            if len(pos) > targets_per_user:
                pos = rng.choice(pos, targets_per_user, replace=False)
            samples += [(seq, int(t)) for t in pos]
        rng.shuffle(samples)
        tot, n = 0.0, 0
        for s in range(0, len(samples), batch_size):
            chunk = samples[s:s + batch_size]
            hist = torch.tensor([left_pad(seq[:t], model.max_hist) for seq, t in chunk], device=device)
            tgt = torch.tensor([seq[t] for seq, t in chunk], device=device)
            loss = model.loss(hist, tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < total_steps:
                sched.step()
            tot += loss.item()
            n += 1
        row = {"epoch": epoch, "loss": tot / max(n, 1)}
        if log_fn:
            row.update(log_fn(model))
        history.append(row)
    return history
