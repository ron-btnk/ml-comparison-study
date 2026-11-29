"""Sampling: turn the model's scores into the next word-piece.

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

Always picking the single most likely token would write the same answer every
time. Drawing at random from the likely ones is what makes two answers to
the same question differ.
"""

from __future__ import annotations

import torch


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
