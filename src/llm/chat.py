"""RonGPT chat: a small language model that answers questions in its own words.

    python run.py chat           make the examples, train, measure, export (about 45 minutes)
    python run.py chat --quick   the same in a minute, only to check that the code runs
    python run.py chat --resume  continue a run that was interrupted (state in models/rongpt_chat_last.pt)

WHAT IT IS
    A decoder-only transformer, the same architecture as the report writer in
    model.py (and as GPT), trained from scratch on this laptop. It reads a
    sequence of tokens and predicts the next one; an answer is written by doing
    that again and again. It is small (about 2 million weights), so it is not
    a general chatbot: it only knows how to talk about this experiment.

HOW AN ANSWER IS MADE (the same idea as "retrieval-augmented generation")

    your question ──► search ──► the best knowledge card (or none)
                                          │
        <bos> your question <card> the card's text <sep>  ──► the transformer
                                          │                     writes the answer,
                                          ▼                     one token at a time
                                     fact-check ──► shown       (sampling = a
                                          │ fails 3 times        different answer
                                          ▼                      each time)
                                 the card's own text is shown

    The search (docs/rongpt.js) finds the facts. The transformer does the
    talking: it reads your words, decides how to open ("Here is why." for a
    why-question, a greeting for "hi"), which parts of the card to tell you
    and in what words, and copies the numbers. The fact-check makes sure it
    did not invent a number or a name that is not on the card.

WHY THE FACTS STAY OUTSIDE THE MODEL
    Two million weights cannot store hundreds of exact scores. A model asked
    for one would write a plausible-looking number (a "hallucination"). So the
    model learns to READ the card and copy from it, which it can do reliably.

TOKENS
    Word pieces with a leading-space marker, as GPT-2 does: "The random forest"
    -> ["The", "▁random", "▁forest"]. Joining them back gives the exact text.
    Every digit is its own token ("0.83" -> "▁0", ".", "8", "3"), so the model
    can copy any number digit by digit, including ones it never saw.

TRAINING DATA (made here, from docs/data/knowledge.js)
    For every card, many (question, answer) pairs:
      questions  built from the card's title and keywords with many phrasings,
                 lower-cased, sometimes with a typo
      answers    an opening that fits the kind of question, the card's
                 sentences (sometimes only some, sometimes with harmless
                 rewordings such as "does not" -> "doesn't"), sometimes a closing line
    Plus small talk (hello, thanks, bye) and off-topic questions, which get
    "I don't know that" in several wordings. The model is graded only on the
    answer part (the loss ignores the question and the card).
"""

from __future__ import annotations

import csv
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch

from mlstudy.config import ROOT, path_of
from mlstudy.errors import StudyError
from mlstudy.results import new_run_id

from . import english
from .model import GPT, GPTConfig, load_checkpoint, save_checkpoint
from .sample import next_token_distribution
from .train import learning_rate, plot_loss

SPECIALS = ["<pad>", "<bos>", "<card>", "<none>", "<sep>", "<eos>", "<unk>"]
PAD, BOS, CARD, NONE, SEP, EOS, UNK = range(len(SPECIALS))
SPACE = "▁"
# A piece is: one digit, or a word (letters, may contain ' or -), or one other character.
PIECE = re.compile(r"(\s*)(\d|[A-Za-z_]+(?:['\-][A-Za-z_]+)*|[^\sA-Za-z0-9])")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
MAX_QUESTION = 32   # tokens of the question the model reads


def pieces(text: str) -> list[str]:
    return [(SPACE if space else "") + p for space, p in PIECE.findall(text)]


def join(tokens: list[str]) -> str:
    return "".join(tokens).replace(SPACE, " ").strip()


def sentences(text: str) -> list[str]:
    """Split a card into sentences (a new sentence starts with a capital letter)."""
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\"])", " ".join(text.split())) if s]


# ----------------------------------------------------------------- the wordings
# How an answer opens depends on the kind of question. The model is never told
# the kind: it has to notice it from the question's words.
OPENERS = {
    "why": ["Here is why.", "Good question. Here is the reasoning.", "The short version:", "There was a reason for that.",
            "Here is what the records say about why.", "Let me explain the reasoning."],
    "how": ["Here is how it works.", "Let me walk you through it.", "Here is how.", "In short:", "It goes like this.",
            "Here is what I know about how that works."],
    "what": ["Here is what I know.", "From my notes:", "Sure.", "Good question.", "Here is the answer.",
             "According to my records:", "Let me look that up.", "Here is what the study says."],
    "yesno": ["Let me check the numbers.", "Here is what the study found.", "The records say this.",
              "Let me look at the results.", "Here is the honest answer.", "Good question. Here are the facts."],
    "other": ["Here is what I found.", "From my records:", "Sure, here you go.", "Here is what I know about that.",
              "Let me look that up.", "Here is the relevant part of my notes."],
}
CLOSERS = ["Ask me if you want more detail.", "Anything else about the study?", "I hope that helps.",
           "You can ask me about any other dataset or model too.", "Want to know more?",
           "The dashboard has the full charts."]
UNKNOWN = ["I don't have that in my records. I only know this experiment: its datasets, models, settings and results.",
           "Sorry, that is not something I know about. Ask me about the study instead.",
           "I can't answer that. My knowledge is only about this experiment.",
           "That is outside what I know. Try asking about a model, a dataset or a result.",
           "I don't know, and I would rather not guess. I can tell you about the study's methods and results.",
           "Nothing in my notes covers that. I only know the experiment I was built for."]
# Small conversation lives in english.py (CHAT): many wordings per intent, natural replies.
SMALL_TALK = english.CHAT
OFF_TOPIC = (["what is the capital of {x}", "who won {x}", "how do i cook {x}", "tell me a joke about {x}",
              "what's the weather in {x}", "who is the president of {x}", "write a poem about {x}",
              "how tall is {x}", "what time is it in {x}", "recommend a film about {x}", "how much does {x} cost"],
             ["france", "the world cup", "pasta", "cats", "london", "brazil", "the moon", "a car", "bitcoin price tomorrow",
              "my homework", "dinosaurs", "the eiffel tower", "football", "japan", "pizza"])
# Rewordings that never change a fact. Each is applied to a sentence with probability one half.
REWORD = [(" does not ", " doesn't "), (" did not ", " didn't "), (" is not ", " isn't "), (" was not ", " wasn't "),
          (" cannot ", " can't "), (" are not ", " aren't "), ("Every ", "Each "), (" because ", " since "),
          ("For example,", "For instance,"), (" is the same for ", " is identical for "), (" It is ", " It's ")]
# Question phrasings, by kind of card. {t} = the card's title or one of its keywords.
ASK_ANY = ["{t}", "{t}?", "tell me about {t}", "what about {t}?", "what do you know about {t}?", "can you explain {t}?",
           "i want to know about {t}", "info on {t} please", "{t}, what can you tell me?", "anything on {t}?",
           # more angles on the same request
           "i don't get {t}", "help with {t}", "more on {t}", "and {t}?", "what about {t} then?",
           "talk me through {t}", "give me the short version of {t}", "summarise {t}", "{t} in one sentence",
           "what should i know about {t}?", "i heard about {t}, what is it?", "could you tell me something about {t}?",
           "say more about {t}", "{t} explained", "what's the story with {t}?", "quick summary of {t}?"]
ASK_BY_KIND = {
    "explain": ["what is {t}?", "how does {t} work?", "explain {t}", "what does {t} mean?", "what's {t}?", "describe {t}",
                "what is the idea behind {t}?", "how would you explain {t} to a beginner?", "what's the point of {t}?",
                "what does {t} do?", "{t} meaning", "definition of {t}", "how was {t} done?", "how did {t} work here?"],
    "why": ["why {t}?", "why was {t} decided?", "what was the reason for {t}?", "why did you do {t}?", "explain the decision on {t}",
            "what was the thinking behind {t}?", "why was {t} needed?", "what made you choose {t}?",
            "was there a reason for {t}?", "why bother with {t}?"],
    "howto": ["how do i {t}?", "how can i {t}?", "where is {t}?", "how to {t}", "which command for {t}?",
              "steps for {t}", "what do i click to {t}?", "i want to {t}", "how would i {t}?"],
    "result": ["how did {t} go?", "what was the result for {t}?", "did {t} work?", "is {t} good?", "how good was {t}?",
               "what score for {t}?", "results for {t}?", "was {t} better than the baseline?",
               "which was best on {t}?", "what was the best for {t}?", "did it work for {t}?",
               "how did {t} perform?", "how accurate was {t}?", "was {t} any good?", "what were the numbers for {t}?",
               "what happened with {t}?", "who won {t}?", "{t} results", "{t} score", "did {t} beat guessing?",
               "how strong was {t}?", "how does {t} compare?", "where does {t} rank?"],
}
KIND_GROUP = {"concept": "explain", "method": "explain", "dataset": "explain", "llm": "explain", "rongpt": "explain",
              "setup": "explain", "leakage": "explain", "decision": "why", "rule": "why", "howto": "howto",
              "score": "result", "result": "result", "pair": "result", "domain": "result", "overall": "result", "run": "result"}


def question_kind(q: str) -> str:
    words = q.lower().replace(",", " ").split() or [""]
    first = words[0]
    if first == "how" and len(words) > 1 and words[1] in ("well", "good", "did", "was", "come"):
        return "why" if words[1] == "come" else "yesno"      # "how well did it do?" asks for a result
    if " ".join(words[:3]) in ("for what reason", "what was the"):
        return "why" if words[2] == "reason" else "what"
    if first in ("why",):
        return "why"
    if first in ("how",):
        return "how"
    if first in ("what", "what's", "which", "who", "explain", "describe", "define"):
        return "what"
    if first in ("is", "are", "did", "does", "was", "were", "can", "do", "has", "have", "could", "would", "should"):
        return "yesno"
    return "other"


def typo(q: str, rng: random.Random) -> str:
    """Swap two neighbouring letters in one word: people make typos, the model should cope."""
    words = q.split()
    long_ = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not long_:
        return q
    i = rng.choice(long_)
    j = rng.randrange(len(words[i]) - 1)
    w = words[i]
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


CASUAL = [(" you ", " u "), (" are ", " r "), ("what is ", "whats "), ("what is ", "wat is "), (" please", " pls"),
          (" because ", " cuz "), ("i am ", "im "), (" your ", " ur ")]


def casual(q: str, rng: random.Random) -> str:
    """Texting style: no question mark, short forms. The meaning stays the same."""
    q = " " + q.rstrip("?").strip() + " "
    for a, b in CASUAL:
        if a in q and rng.random() < 0.6:
            q = q.replace(a, b, 1)
    return q.strip()


# ----------------------------------------------------------------- the knowledge cards
def load_cards(cfg: dict) -> dict:
    path = path_of(cfg, "docs_dir") / "data" / "knowledge.js"
    if not path.exists():
        raise StudyError("The knowledge base is missing.", "Build it first:  python run.py knowledge")
    text = path.read_text(encoding="utf-8")
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def card_text(card: dict, max_tokens: int) -> str:
    """The card as the model reads it: whole sentences, up to max_tokens."""
    out, n = [], 0
    for s in sentences(card["text"]):
        k = len(pieces(" " + s))
        if out and n + k > max_tokens:
            break
        out.append(s)
        n += k
    text = " ".join(out)
    if n > max_tokens:                 # a single very long sentence: cut it
        text = join(pieces(text)[:max_tokens])
    return text


def make_answer(question: str, body: list[str], rng: random.Random) -> str:
    parts = []
    if rng.random() < 0.8:
        parts.append(rng.choice(OPENERS[question_kind(question)]))
    keep = [body[0]] + [s for s in body[1:] if len(body) <= 2 or rng.random() < 0.8]
    for s in keep:
        s = " " + s
        for a, b in REWORD:
            if a in s and rng.random() < 0.5:
                s = s.replace(a, b)
        parts.append(s.strip())
    if rng.random() < 0.25:
        parts.append(rng.choice(CLOSERS))
    return " ".join(parts)


def make_examples(K: dict, per_card: int, max_card: int, seed: int) -> list[dict]:
    """(question, card, answer) triples; card = None means "no card found"."""
    rng = random.Random(seed)
    out = []
    for card in K["cards"]:
        text = card_text(card, max_card)
        body = sentences(text)
        topics = [card["title"].lower()] + [k.lower() for k in card["keywords"]]
        forms = ASK_ANY + ASK_BY_KIND.get(KIND_GROUP.get(card["kind"], ""), [])
        for _ in range(per_card):
            core = english.say_differently(rng.choice(forms).format(t=rng.choice(topics)), rng)
            # The opening is chosen from the bare question; the model sees it inside
            # everyday extra words ("sorry, quick question: ..."), so it has to find
            # the "why" or "how" wherever it is.
            q = english.frame(core, rng)
            if rng.random() < 0.25:
                q = typo(q, rng)
                if rng.random() < 0.3:
                    q = typo(q, rng)
            if rng.random() < 0.2:
                q = casual(q, rng)
            out.append({"q": q, "card": text, "a": make_answer(core, body, rng), "id": card["id"]})
    n_extra = max(20, len(out) // 15)
    form, things = OFF_TOPIC
    for _ in range(n_extra):
        # Off-topic: half from the old list, half everyday-life sentences in A2 English.
        oq = rng.choice(form).format(x=rng.choice(things)) if rng.random() < 0.5 else english.everyday(rng)
        out.append({"q": english.frame(oq, rng), "card": None, "a": rng.choice(UNKNOWN), "id": None})
        qs, answers = SMALL_TALK[rng.choice(list(SMALL_TALK))]
        q = rng.choice(qs) + rng.choice(["", "", "!", "?", " :)"])
        out.append({"q": q, "card": None, "a": rng.choice(answers), "id": None})
    rng.shuffle(out)
    return out


# ----------------------------------------------------------------- tokenizer
class ChatTokenizer:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.id_of = {t: i for i, t in enumerate(tokens)}

    @classmethod
    def build(cls, K: dict, examples: list[dict]) -> "ChatTokenizer":
        """Every piece that occurs in the cards or the examples. Digits and the
        lower-case letters are always included, so any number can be written."""
        c = Counter()
        for card in K["cards"]:
            c.update(pieces(card["text"]))
        for e in examples:
            c.update(pieces(e["q"]))
            c.update(pieces(" " + e["a"]))      # as in training: the answer follows <sep> with a space
        # Basic English (english.py): every A2 word gets a token, with and without
        # the leading space, even if no example happens to use it.
        for w in english.vocabulary() + list(".,?!:;'\"()-"):
            for p in pieces(w):
                c[p] += 0
                c[SPACE + p] += 0
        base = [d for d in "0123456789"] + [SPACE + d for d in "0123456789"]
        return cls(SPECIALS + base + sorted(t for t in c if t not in base))

    def encode(self, text: str) -> list[int]:
        return [self.id_of.get(t, UNK) for t in pieces(text)]

    def prompt(self, question: str, card: str | None) -> list[int]:
        q = self.encode(question.lower().strip())[:MAX_QUESTION]
        return [BOS] + q + [CARD] + (self.encode(card) if card else [NONE]) + [SEP]

    def decode(self, ids: list[int]) -> str:
        return join([self.tokens[i] for i in ids if i >= len(SPECIALS) or i == UNK])


# ----------------------------------------------------------------- fact-check
# Everything RonGPT says that is not copied from a card: openers, closers, small talk, "I don't know".
def own_phrases() -> list[str]:
    out = [p for ps in OPENERS.values() for p in ps] + CLOSERS + UNKNOWN
    for _, answers in SMALL_TALK.values():
        out += answers
    return out


def _grams(tokens: list[str], n: int = 3) -> set:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _bare(text: str) -> list[str]:
    """Pieces without the space marker, after undoing the harmless rewordings
    ("doesn't" -> "does not"), so a reworded sentence still matches its card."""
    text = " " + text + " "
    for a, b in REWORD:
        text = text.replace(b, a)
    return [p.lstrip(SPACE) for p in pieces(text)]


MIN_COVERAGE = 0.8


def fact_check(answer: str, card: str | None, names: list[str], unk: bool = False,
               phrases: list[str] | None = None) -> tuple[bool, list[str]]:
    """The same rules as factCheck() in docs/rongpt.js:
       1. not empty, and no unknown word pieces
       2. every number in the answer is on the card (no card: no numbers at all)
       3. no model or dataset name that is not on the card
       4. with a card, the answer really uses it: a run of at least 8 tokens
          (or a whole sentence of the card, if shorter) copied from it
       5. no made-up text: at least 80% of the answer's three-piece phrases
          come from the card or from RonGPT's own fixed phrases. A small model
          can stitch real fragments into nonsense; this catches it."""
    problems = [] if answer.strip() else ["empty answer"]
    if unk:
        problems.append("contains an unknown word")
    norm = lambda n: n.replace(",", "")
    allowed = {norm(n) for n in NUMBER.findall(card or "")}
    wrong = [n for n in NUMBER.findall(answer) if norm(n) not in allowed]
    if wrong:
        problems.append("numbers not on the card: " + ", ".join(wrong))
    low_a, low_c = answer.lower(), (card or "").lower()
    extra = [n for n in names if n in low_a and n not in low_c]
    if extra:
        problems.append("names not on the card: " + ", ".join(extra))
    a = _bare(answer)
    if card:
        c = _bare(card)
        need = min([8, len(c)] + [len(_bare(x)) for x in sentences(card)])   # a short card sentence counts whole
        grams = {tuple(c[i:i + need]) for i in range(len(c) - need + 1)}
        if not any(tuple(a[i:i + need]) in grams for i in range(len(a) - need + 1)):
            problems.append("does not use the card")
    known = _grams(_bare(card or ""))
    for p in (own_phrases() if phrases is None else phrases):
        known |= _grams(_bare(p))
    mine = _grams(a)
    if mine:
        unknown = sum(g not in known for g in mine)
        # Joining two sentences creates up to 2 phrases that belong to neither: allowed.
        joins = 2 * max(1, len(sentences(answer)))
        cover = 1 - unknown / len(mine)
        if unknown > max(joins, (1 - MIN_COVERAGE) * len(mine)):
            problems.append(f"made-up text: only {cover:.0%} of its phrases are from the card")
    return not problems, problems


def names_of(K: dict) -> list[str]:
    """Model and dataset names, lower-case, as they appear in card text."""
    out = {t.lower() for t in K["names"]["models"].values()}
    out |= {d.replace("_", " ").replace("=x", "").lower() for d in K["names"]["datasets"]}
    return sorted(n for n in out if len(n) > 3)


# ----------------------------------------------------------------- writing
def banned(written: list[int], n: int) -> list[int]:
    """No-repeat n-gram blocking: the pieces that would repeat an n-piece phrase
    already in the answer. Small models easily loop ("the datasets and the
    datasets and ..."); forbidding exact repeats of 3 pieces stops that without
    touching anything else. The same rule runs in docs/rongpt.js."""
    if n <= 0 or len(written) < n - 1:
        return []
    tail = tuple(written[len(written) - n + 1:])
    return [written[i + n - 1] for i in range(len(written) - n + 1) if tuple(written[i:i + n - 1]) == tail]



@torch.no_grad()
def answer(model: GPT, tok: ChatTokenizer, question: str, card: str | None, s: dict,
           generator: torch.Generator | None = None) -> tuple[str, bool]:
    ids = tok.prompt(question, card)
    start = len(ids)
    for _ in range(s["max_new_tokens"]):
        if len(ids) >= model.cfg.block_size:
            break
        logits, _ = model(torch.tensor([ids]))
        scores = logits[0, -1].clone()
        scores[banned(ids[start:], s.get("no_repeat_ngram", 3))] = float("-inf")
        probs = next_token_distribution(scores, s["temperature"], s["top_k"], s["top_p"])
        nxt = int(torch.multinomial(probs, 1, generator=generator))
        if nxt == EOS:
            break
        ids.append(nxt)
    return tok.decode(ids[start:]), UNK in ids[start:]


# ----------------------------------------------------------------- training
def settings(cfg: dict) -> dict:
    c = json.loads(json.dumps(cfg["llm"]["chat"]))
    if cfg.get("quick"):
        for k, v in (c.get("quick") or {}).items():
            c[k] = {**c[k], **v} if isinstance(v, dict) else v
    return c


def tensors(examples: list[dict], tok: ChatTokenizer, block: int):
    x = torch.full((len(examples), block), PAD, dtype=torch.long)
    y = torch.full((len(examples), block), -100, dtype=torch.long)
    kept = 0
    for e in examples:
        p = tok.prompt(e["q"], e["card"])
        ids = p + tok.encode(" " + e["a"])[0:] + [EOS]
        if len(ids) - 1 > block:
            continue                                   # too long for the model: left out
        x[kept, :len(ids) - 1] = torch.tensor(ids[:-1])
        tgt = torch.tensor(ids[1:])
        tgt[:len(p) - 1] = -100                        # no grade for repeating the question and card
        y[kept, :len(ids) - 1] = tgt
        kept += 1
    return x[:kept], y[:kept]


def train(cfg: dict, log=print) -> dict:
    c, seed = settings(cfg), cfg["llm"]["seed"]
    m, t = c["model"], c["train"]
    torch.manual_seed(seed)
    if t.get("threads"):
        torch.set_num_threads(t["threads"])
    K = load_cards(cfg)
    examples = make_examples(K, c["examples_per_card"], c["max_card_tokens"], seed)
    tok = ChatTokenizer.build(K, examples)
    n_val = max(50, len(examples) // 20)
    x_tr, y_tr = tensors(examples[n_val:], tok, m["block_size"])
    x_va, y_va = tensors(examples[:n_val], tok, m["block_size"])
    model = GPT(GPTConfig(vocab_size=len(tok.tokens), **m))
    n_params = model.n_parameters()
    log(f"  {len(K['cards'])} knowledge cards -> {len(x_tr):,} training examples, vocabulary {len(tok.tokens):,} pieces, "
        f"{n_params:,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    tag = "_quick" if cfg.get("quick") else ""
    models_dir = ROOT / cfg["llm"]["models_dir"]
    models_dir.mkdir(exist_ok=True)
    ckpt = models_dir / f"rongpt_chat{tag}.pt"            # the best model so far (lowest validation loss)
    last_path = models_dir / f"rongpt_chat{tag}_last.pt"  # everything needed to continue an interrupted run
    run_id = new_run_id()
    lengths = (x_tr != PAD).sum(dim=1)
    history, best, first = [], float("inf"), 0
    if cfg.get("resume") and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["tokens"] != tok.tokens or state["config"] != m:
            raise StudyError("The saved run used other knowledge cards or model settings, so it cannot be continued.",
                             "Start afresh:  python run.py chat")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimiser"])
        torch.set_rng_state(state["rng"])
        history, best, first = state["history"], state["best"], state["step"] + 1
        log(f"  resuming at step {first} (best validation loss so far {best:.3f})")
    start = time.time() - (history[-1]["minutes"] * 60 if history else 0)
    deadline = time.time() + t["max_minutes"] * 60
    model.train()
    for step in range(first, t["steps"]):
        for g in opt.param_groups:
            g["lr"] = learning_rate(step, t)
        rows = torch.randint(0, len(x_tr), (t["batch_size"],))
        width = int(lengths[rows].max())
        _, loss = model(x_tr[rows, :width], y_tr[rows, :width])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last, late = step == t["steps"] - 1, time.time() > deadline
        if step % t["eval_every"] == 0 or last or late:
            model.eval()
            with torch.no_grad():
                val = sum(model(x_va[i:i + 32], y_va[i:i + 32])[1].item() for i in range(0, len(x_va), 32)) / ((len(x_va) + 31) // 32)
            model.train()
            minutes = (time.time() - start) / 60
            history.append({"step": step, "train_loss": round(loss.item(), 4), "val_loss": round(val, 4), "minutes": round(minutes, 2)})
            log(f"    step {step:>5}/{t['steps']}  train loss {loss.item():.3f}  val loss {val:.3f}  ({minutes:.1f} min)")
            if val < best:
                best = val
                save_checkpoint(ckpt, model, {"tokens": tok.tokens, "step": step, "val_loss": val, "n_parameters": n_params,
                                              "n_examples": len(x_tr), "knowledge": K.get("generated")})
            # Written to a temporary file first, so a run killed mid-write cannot destroy the last good state.
            torch.save({"model": model.state_dict(), "optimiser": opt.state_dict(), "rng": torch.get_rng_state(),
                        "step": step, "history": history, "best": best, "tokens": tok.tokens, "config": m}, last_path.with_suffix(".tmp"))
            last_path.with_suffix(".tmp").replace(last_path)
        if late and not last:
            log(f"    stopped at the time limit ({t['max_minutes']} minutes). Continue with:  python run.py chat --resume")
            break
    csv_path = path_of(cfg, "results_dir") / f"chat_loss{tag}_{run_id}.csv"
    with open(csv_path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    plot_loss(history, "RonGPT chat", csv_path.with_suffix(".png"))
    log(f"    best validation loss {best:.3f}. Loss curve: {csv_path.with_suffix('.png').relative_to(ROOT)}")
    return {"ckpt": ckpt, "run_id": run_id}


# ----------------------------------------------------------------- measuring
def evaluate(cfg: dict, ckpt: Path, run_id: str, log=print) -> dict:
    """How often does an answer pass the fact-check, and how different are
    answers to the same question? New phrasings (another seed) of questions,
    always with the right card (this measures the writing, not the search)."""
    c = settings(cfg)
    model, meta = load_checkpoint(ckpt)
    tok = ChatTokenizer(meta["tokens"])
    K = load_cards(cfg)
    names = names_of(K)
    tests = [e for e in make_examples(K, 1, c["max_card_tokens"], seed=12345)][:c["eval"]["n_questions"]]
    gen = torch.Generator().manual_seed(0)
    passed, samples = 0, []
    for e in tests:
        a, unk = answer(model, tok, e["q"], e["card"], c["sample"], gen)
        ok, problems = fact_check(a, e["card"], names, unk)
        passed += ok
        samples.append({"question": e["q"], "card": e["id"], "answer": a, "passed": ok, "problems": problems})
    variety = []
    for e in [x for x in tests if x["card"]][:3]:
        outs = [answer(model, tok, e["q"], e["card"], c["sample"], gen)[0] for _ in range(c["eval"]["n_samples_same_question"])]
        variety.append({"question": e["q"], "distinct": len(set(outs)), "of": len(outs), "answers": outs})
    res = {"model": ckpt.name, "n_questions": len(tests), "pass_rate": passed / max(1, len(tests)),
           "variety": variety, "samples": samples}
    tag = "_quick" if cfg.get("quick") else ""
    path = path_of(cfg, "results_dir") / f"chat_eval{tag}_{run_id}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log(f"    fact-check passed: {passed}/{len(tests)}  |  distinct answers to one question: "
        + ", ".join(f"{v['distinct']}/{v['of']}" for v in variety) + f"  -> {path.relative_to(ROOT)}")
    return res


# ----------------------------------------------------------------- export to the web page
def export(cfg: dict, ckpt: Path, ev: dict | None, log=print) -> Path:
    import base64

    import numpy as np
    c = settings(cfg)
    model, meta = load_checkpoint(ckpt)
    tok = ChatTokenizer(meta["tokens"])
    f4 = lambda t: {"b64": base64.b64encode(t.detach().numpy().astype("<f4").tobytes()).decode(), "dtype": "f4",
                    "shape": list(t.shape)}
    weights = {k: f4(v) for k, v in model.state_dict().items() if k != "head.weight"}
    K = load_cards(cfg)
    # Check data for tests/test_chat.js: PyTorch's scores for the first answer token.
    q, card = "how many seeds were used?", card_text(K["cards"][0], c["max_card_tokens"])
    with torch.no_grad():
        logits = model(torch.tensor([tok.prompt(q, card)]))[0][0, -1]
    data = {"config": meta["config"], "n_parameters": meta["n_parameters"], "step": meta["step"],
            "val_loss": meta["val_loss"], "n_examples": meta.get("n_examples"), "knowledge": meta.get("knowledge"),
            "quick": bool(cfg.get("quick")), "generated": time.strftime("%Y-%m-%d %H:%M"),
            "tokens": tok.tokens, "weights": weights, "sample": c["sample"], "max_card_tokens": c["max_card_tokens"],
            "max_question": MAX_QUESTION, "names": names_of(K), "phrases": own_phrases(), "reword": REWORD, "min_coverage": MIN_COVERAGE,
            "eval": {k: ev[k] for k in ("pass_rate", "n_questions")} | {"variety": [{k: v[k] for k in ("question", "distinct", "of")} for v in ev["variety"]]} if ev else None,
            "check": {"question": q, "card": card, "prompt": tok.prompt(q, card), "logits": np.round(logits.numpy(), 5).tolist()}}
    path = path_of(cfg, "docs_dir") / "data" / "rongpt_chat.js"
    path.write_text("// Generated by `python run.py chat`. Do not edit by hand.\nvar RONGPT_CHAT = "
                    + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    log(f"    -> {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def run(cfg: dict, log=print) -> None:
    out = train(cfg, log)
    ev = evaluate(cfg, out["ckpt"], out["run_id"], log)
    export(cfg, out["ckpt"], ev, log)
