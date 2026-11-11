"""Sampling: use a trained model to write a report.

The model outputs a score for every token in the vocabulary. Turning those
scores into ONE chosen token is called sampling, and it has three dials:

  temperature   divides the scores before they become probabilities.
                below 1 = sharper: the favourite gets even more likely (safer, more repetitive)
                above 1 = flatter: unlikely tokens get a real chance (more varied, more mistakes)
                Around 0.7-0.9 gives varied wording without many errors.
  top-k         only the k most likely tokens may be chosen at all.
  top-p         only the smallest group of tokens whose probabilities add up
                to p may be chosen ("nucleus sampling"). Unlike top-k, the
                group shrinks when the model is sure and grows when it is not.

Always picking the single most likely token would write the same report every
time. Drawing at random from the likely ones is what makes two reports for
the same input differ.
"""

from __future__ import annotations

import torch

from .check import check_report
from .model import GPT
from .tokenizer import Tokenizer, detokenize


def next_token_distribution(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Scores for the next token -> probabilities, after the three dials."""
    logits = logits / max(temperature, 1e-6)
    if top_k and top_k < logits.numel():
        cutoff = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))       # remove everything below the k-th best
    probs = torch.softmax(logits, dim=-1)
    if top_p and top_p < 1.0:
        ordered, index = torch.sort(probs, descending=True)
        # Keep tokens until their running total reaches top_p (always keep the first).
        keep = torch.cumsum(ordered, dim=-1) - ordered < top_p
        probs = torch.zeros_like(probs).scatter(0, index[keep], ordered[keep])
        probs = probs / probs.sum()
    return probs


@torch.no_grad()   # no gradients needed: we are not training here
def generate(model: GPT, tok: Tokenizer, block: dict, variant: str, temperature: float = 0.8, top_k: int = 40,
             top_p: float = 0.95, max_new_tokens: int = 120, generator: torch.Generator | None = None,
             trace: bool = False) -> dict:
    """Write one report for `block`.

    Returns the finished text, the word list used by the fact-check, and
    (if trace=True) what the model considered at every step.
    """
    prompt = tok.encode_prompt(block, variant)
    ids = list(prompt)
    steps = []
    for _ in range(max_new_tokens):
        window = torch.tensor([ids[-model.cfg.block_size:]])      # the model can read at most block_size tokens
        logits, _ = model(window)
        probs = next_token_distribution(logits[0, -1], temperature, top_k, top_p)
        chosen = int(torch.multinomial(probs, 1, generator=generator))   # draw one token at random
        if trace:
            top = torch.topk(probs, 6)
            # Where was the model "looking" when it chose this token? Take the
            # last block's attention from the newest position back to each
            # token of the stats block (only recorded if keep_attention is on).
            attention = model.blocks[-1].attention.last_attention
            looked_at = ([round(float(a), 3) for a in attention[0, -1, :len(prompt)]]
                         if attention is not None and len(ids) <= model.cfg.block_size else None)
            steps.append({"chosen": tok.tokens[chosen], "attention": looked_at,
                          "candidates": [{"token": tok.tokens[int(i)], "p": round(float(p), 4)}
                                         for p, i in zip(top.values, top.indices) if p > 0]})
        if chosen == tok.eos_id:
            break
        ids.append(chosen)
    words = tok.to_words(ids[len(prompt):], block)     # placeholders -> real numbers happens here
    ok, problems = check_report(words, block)
    out = {"text": detokenize(words), "words": words, "verified": ok, "problems": problems}
    if trace:
        out["trace"] = {"prompt": [tok.tokens[i] for i in prompt], "steps": steps}
    return out


def write_verified(model: GPT, tok: Tokenizer, block: dict, variant: str, settings: dict,
                   generator: torch.Generator | None = None) -> dict:
    """Try a few times to get a report that passes the fact-check.
    If none does, the caller uses the template report instead."""
    result = {}
    for attempt in range(1, settings["attempts"] + 1):
        result = generate(model, tok, block, variant, settings["temperature"], settings["top_k"],
                          settings["top_p"], settings["max_new_tokens"], generator)
        result["attempts"] = attempt
        if result["verified"]:
            break
    return result
