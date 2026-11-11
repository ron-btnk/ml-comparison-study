"""A small decoder-only transformer (the architecture behind GPT), from scratch.

WHAT IT DOES
    Given a sequence of tokens, it predicts the NEXT token. That is all.
    Writing a report is just doing that again and again: predict a token,
    append it, predict the next one.

THE PARTS, IN THE ORDER DATA FLOWS THROUGH THEM

    token ids                     e.g. [1, 57, 9, 203, ...]
        |
    token embedding               each id becomes a vector of d_model numbers
    + position embedding          plus a vector that says "I am the 7th token"
        |                         (attention by itself has no sense of order)
    N x transformer block:
        self-attention            every position looks back at earlier positions
                                  and pulls in the information it needs
        feed-forward network      a small network applied to each position,
                                  to process what attention gathered
        |
    final layer norm
        |
    output head                   a score ("logit") for every word in the
                                  vocabulary: how likely is it to come next?

"DECODER-ONLY" and "CAUSAL"
    A position may only look at positions BEFORE it, never ahead. Otherwise
    the model could cheat during training by reading the answer. This rule is
    enforced inside the attention step (the "causal mask").

SIZE
    With the default settings in config.yaml (6 layers, width 192) the model
    has about 2.8 million parameters. The largest current language models have
    hundreds of billions. This one is small enough to train on a laptop CPU.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int        # number of distinct tokens
    block_size: int        # longest sequence the model can read
    n_layers: int          # how many transformer blocks are stacked
    n_heads: int           # attention heads per block (d_model must divide evenly)
    d_model: int           # width: the length of the vector that represents one token
    dropout: float         # share of activations randomly zeroed in training (fights memorising)


class SelfAttention(nn.Module):
    """Lets each position gather information from the positions before it.

    For every position three vectors are computed:
        query  "what am I looking for?"
        key    "what do I contain?"
        value  "what do I pass on if someone attends to me?"
    A position's query is compared with every earlier position's key. The
    better the match, the more of that position's value is mixed in.
    Several "heads" do this in parallel, each free to look for something else
    (one might track which model is being discussed, another the verdict).
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)   # one layer that produces query, key and value
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout
        # For the visualisation only: when keep_attention is True, the
        # attention weights of the latest call are stored in last_attention.
        self.keep_attention = False
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).split(width, dim=2)
        # Reshape to (batch, heads, length, width/heads) so each head works on its own slice.
        shape = (batch, length, self.n_heads, width // self.n_heads)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        if self.keep_attention:
            # The same computation written out step by step, so the weights can be kept.
            scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))          # how well each query matches each key
            future = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(future, float("-inf"))                # causal mask: no looking ahead
            weights = torch.softmax(scores, dim=-1)                           # each row sums to 1
            self.last_attention = weights.mean(dim=1)                         # average over the heads
            out = weights @ v
        else:
            # PyTorch's built-in, faster version of exactly the lines above.
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                 dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    """One transformer block: attention, then a feed-forward network.

    Two details that make deep networks trainable:
      * residual connections: each part ADDS its result to its input
        (x = x + part(x)) instead of replacing it, so information and
        gradients can flow straight through the stack
      * layer normalisation before each part keeps the numbers in a steady range
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attention = SelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),   # widen ...
            nn.GELU(),                                 # ... apply a smooth non-linearity ...
            nn.Linear(4 * cfg.d_model, cfg.d_model),   # ... and narrow again
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: the table that turns a token into a vector and the
        # layer that turns a vector back into token scores share one matrix.
        # It saves parameters and usually helps small models.
        self.head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Small random starting values, the standard choice for transformers.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def keep_attention(self, on: bool) -> None:
        """Switch attention recording on or off in every block."""
        for block in self.blocks:
            block.attention.keep_attention = on

    def forward(self, ids: torch.Tensor, targets: torch.Tensor | None = None):
        """ids: (batch, length) token ids. Returns logits (batch, length, vocab)
        and, if targets are given, the training loss."""
        length = ids.shape[1]
        assert length <= self.cfg.block_size, "sequence longer than block_size"
        positions = torch.arange(length, device=ids.device)
        x = self.dropout(self.token_embedding(ids) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.final_norm(x))
        loss = None
        if targets is not None:
            # Cross-entropy: how surprised was the model by the true next token?
            # Positions marked -100 (the stats block and the padding) are ignored:
            # the model is only graded on writing the report.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss


def save_checkpoint(path, model: GPT, extra: dict) -> None:
    torch.save({"config": asdict(model.cfg), "state": model.state_dict(), **extra}, path)


def load_checkpoint(path) -> tuple[GPT, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    model.eval()   # switch off dropout: we are using the model, not training it
    return model, ckpt
