from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from recsys.reasoning.evaluate import evaluate_reasoning
from recsys.reasoning.model import ReasoningRecommender, add_lora, load_base, tiny_base
from recsys.utils import get_device, load_json, load_pickle, log, save_json, set_seed


def markdown(res: dict) -> str:
    md = ["\n## 7. Reasoning recommender (LLM thinks, then picks from 20 E2L3AE candidates)\n",
          f"Base model: `{res['base_model']}` + LoRA · trained on {res['n_train_examples']} synthetic reasoning traces · "
          f"evaluated on {res['eval']['n_users']} test users · next movie inside the 20 candidates for "
          f"{res['eval']['next_movie_in_candidates']:.1%} of users (= the best any re-ranker can do).\n\n",
          "| Variant | HitRate@1 | HitRate@10 | NDCG@10 | seconds/user |\n|---|---|---|---|---|\n"]
    sec = res["eval"]["seconds_per_user"]
    for name, m in res["eval"]["variants"].items():
        s = sec["reasoning"] if name == "llm_reasoning" else sec["direct"] if name == "llm_direct_answer" else 0.0
        md.append(f"| {name} | {m['HitRate@1']:.4f} | {m['HitRate@10']:.4f} | {m['NDCG@10']:.4f} | {s:.2f} |\n")
    md.append("\nExample reasoning (for screenshots):\n\n")
    for ex in res["eval"]["examples"][:3]:
        md.append(f"- **History (last):** {', '.join(ex['history'][-4:])}\n  **Model reasoning:** {ex['reasoning']}\n"
                  f"  **Recommended:** {', '.join(ex['recommended'])} · **Actually watched next:** {ex['actual_next_movie']}\n")
    return "".join(md)


def main(a) -> None:
    set_seed(a.seed)
    art = ROOT / a.artifacts
    device = get_device()
    data = load_pickle(art / "data.pkl")
    W = np.load(art / "lae_models.npz")["W_e2l3ae"]
    builder = ReasoningRecommender(None, None, data, W, a.candidates, seed=a.seed)
    examples = builder.make_examples(a.examples)
    log.info("Built %d training examples. Example target:\n%s", len(examples), examples[0][1])
    if a.base == "tiny":
        base, tok = tiny_base([p + " " + t for p, t in examples], device)
        model = add_lora(base, r=4)
    else:
        base, tok = load_base(a.base, device)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        model = add_lora(base, r=a.lora_r)
    model.print_trainable_parameters()
    rr = ReasoningRecommender(model, tok, data, W, a.candidates, max_new_tokens=a.max_new_tokens, device=device, seed=a.seed)
    hist = rr.fit(examples, epochs=a.epochs, batch_size=a.batch_size, grad_accum=a.grad_accum, lr=a.lr)
    if a.base != "tiny":
        base.gradient_checkpointing_disable()
        base.config.use_cache = True
    if a.base != "tiny":
        rr.save(art / "reasoning", a.base)
    res = {"base_model": a.base, "n_train_examples": len(examples), "train_history": hist,
           "eval": evaluate_reasoning(rr, data, a.eval_users)}
    results = load_json(art / "results.json") if (art / "results.json").exists() else {}
    results["reasoning"] = res
    save_json(results, art / "results.json")
    md_path = art / "results.md"
    md = md_path.read_text(encoding="utf-8") if md_path.exists() else "# Results\n"
    md = md.split("\n## 7. Reasoning recommender")[0] + markdown(res)
    md_path.write_text(md, encoding="utf-8")
    log.info("Reasoning results added to %s", md_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hugging Face causal LM, or 'tiny' for a smoke test")
    p.add_argument("--examples", type=int, default=3000)
    p.add_argument("--candidates", type=int, default=20)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--eval-users", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
