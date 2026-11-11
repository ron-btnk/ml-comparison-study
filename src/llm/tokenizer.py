"""Tokenizer: text <-> lists of integers.

A neural network cannot read letters. It reads numbers. A tokenizer cuts text
into pieces ("tokens") and gives every distinct piece an integer id.

WORD-LEVEL TOKENS
    The generator only ever uses a few hundred different words, so each word
    (and each punctuation mark) is one token. This keeps sequences short and
    the model small. The cost: the model can never write a word it has not
    seen. For a report-writer with a fixed vocabulary that is acceptable.

THE TWO WAYS OF HANDLING NUMBERS (the experiment in this folder)
    A score such as 0.916 is not a word from a fixed list: there are endless
    possible numbers. Two solutions are implemented and compared.

    variant "placeholder"
        The model never sees or writes digits. It writes the token
        <best_score> where the best model's score belongs and <base_score>
        for the baseline's. Ordinary code then swaps in the real numbers.
        The model only has to learn WHERE a number goes.

    variant "digits"
        Numbers are spelled out one character at a time: 0.916 becomes the
        five tokens  #0 #. #9 #1 #6  in the input, and the model must
        reproduce those characters, in order, in its output. The "#" marks a
        token as part of a number so they can be glued back together.
        The model has to learn to COPY, which is much harder.

SPECIAL TOKENS
    <pad>  filler so that all sequences in a batch have the same length
    <bos>  "beginning of sequence"
    <sep>  separates the stats block (input) from the report (output)
    <eos>  "end of sequence": the model writes this when the report is finished
"""

from __future__ import annotations

import re

from .generator import BASE, BEST, VERDICTS, all_pieces

PAD, BOS, SEP, EOS = "<pad>", "<bos>", "<sep>", "<eos>"
SPECIALS = [PAD, BOS, SEP, EOS, BEST, BASE]
NUMBER_CHARS = [f"#{c}" for c in "0123456789.,-"]
# Words used in the stats block: "domain = medical ; best = random forest ; ..."
PROMPT_WORDS = ["domain", "best", "best_score", "baseline", "base_score", "verdict", "=", ";"] + VERDICTS
PUNCTUATION = ["."]   # the full stop that ends each sentence (other marks come from the pieces)
VARIANTS = ("placeholder", "digits")


def number_to_tokens(number: str) -> list[str]:
    """'0.916' -> ['#0', '#.', '#9', '#1', '#6']"""
    return [f"#{c}" for c in number]


class Tokenizer:
    def __init__(self):
        words = set()
        for piece in all_pieces():
            # Remove the slot markers such as {M} or {d}; what is left are real words.
            words.update(re.sub(r"\{\w+\}", " ", piece).split())
        # A fixed order (specials first, then sorted words) means the same id
        # for the same token on every run, so a saved model stays usable.
        fixed = SPECIALS + NUMBER_CHARS + PROMPT_WORDS + PUNCTUATION
        self.tokens = list(dict.fromkeys(fixed + sorted(words)))   # drop duplicates, keep order
        self.id_of = {t: i for i, t in enumerate(self.tokens)}
        self.pad_id, self.bos_id, self.sep_id, self.eos_id = (self.id_of[t] for t in (PAD, BOS, SEP, EOS))

    def __len__(self) -> int:
        return len(self.tokens)

    # ------------------------------------------------------------- encoding
    def _ids(self, words: list[str]) -> list[int]:
        try:
            return [self.id_of[w] for w in words]
        except KeyError as missing:
            raise ValueError(f"The word {missing} is not in the vocabulary. The model can only use "
                             f"words that appear in src/llm/generator.py.") from None

    def _score(self, placeholder: str, value: str, variant: str) -> list[str]:
        return [placeholder] if variant == "placeholder" else number_to_tokens(value)

    def prompt_tokens(self, block: dict, variant: str) -> list[str]:
        """The stats block as tokens. Same layout for both variants; only the
        way the two scores are written differs."""
        return ([BOS, "domain", "="] + block["domain"].split()
                + [";", "best", "="] + block["best_model"].split()
                + [";", "best_score", "="] + self._score(BEST, block["best_score"], variant)
                + [";", "baseline", "="] + block["baseline"].split()
                + [";", "base_score", "="] + self._score(BASE, block["baseline_score"], variant)
                + [";", "verdict", "=", block["verdict"], SEP])

    def report_tokens(self, text: str, block: dict, variant: str) -> list[str]:
        """A generator report (which contains <best_score>/<base_score>) as tokens."""
        out = []
        for word in text.split():
            if word == BEST:
                out += self._score(BEST, block["best_score"], variant)
            elif word == BASE:
                out += self._score(BASE, block["baseline_score"], variant)
            else:
                out.append(word)
        return out + [EOS]

    def encode_prompt(self, block: dict, variant: str) -> list[int]:
        return self._ids(self.prompt_tokens(block, variant))

    def encode_example(self, example: dict, variant: str) -> tuple[list[int], int]:
        """Full training sequence, plus the position where the report starts."""
        prompt = self.prompt_tokens(example["block"], variant)
        return self._ids(prompt + self.report_tokens(example["text"], example["block"], variant)), len(prompt)

    # ------------------------------------------------------------- decoding
    def to_words(self, ids: list[int], block: dict | None = None) -> list[str]:
        """Token ids -> words. Number characters are glued back into numbers,
        and placeholders are replaced by the block's real scores."""
        words, digits = [], ""
        for i in ids:
            tok = self.tokens[i]
            if tok in NUMBER_CHARS:
                digits += tok[1]
                continue
            if digits:
                words.append(digits)
                digits = ""
            if tok in (PAD, BOS, SEP, EOS):
                continue
            if block is not None and tok == BEST:
                tok = block["best_score"]
            elif block is not None and tok == BASE:
                tok = block["baseline_score"]
            words.append(tok)
        if digits:
            words.append(digits)
        return words


def detokenize(words: list[str]) -> str:
    """Turn spaced-out lower-case words into normal-looking sentences:
    'random forest led at 0.916 . that gap ...' -> 'Random forest led at 0.916. That gap ...'"""
    text = " ".join(words)
    for mark in (",", ".", ":", ";", ")"):
        text = text.replace(f" {mark} ", f"{mark} ")
    text = re.sub(r" ([,.:;)])$", r"\1", text).replace("( ", "(")
    # Capital letter at the start and after each full stop that ends a sentence.
    return re.sub(r"(^|\. )([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
