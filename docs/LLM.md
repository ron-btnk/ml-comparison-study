# RonGPT: the study's own small language model

RonGPT is a small language model built and trained from scratch for this project. It reads a
block of statistics about one part of the study and writes a 2 to 4 sentence report in plain
English. It runs entirely on this computer: no API key, no outside service.

This page explains how it works, what it can and cannot do, how it was tested, and how to
retrain it. The code is in `src/llm/` and every file starts with an explanation of its own.

## What goes in and what comes out

Input, a "stats block" with five facts:

```
domain = medical ; best = random forest ; best_score = 0.916 ;
baseline = majority ; base_score = 0.500 ; verdict = significant
```

Output, for example:

> Clearly, in the medical track, the random forest model beat the majority baseline, 0.916 to
> 0.500. The significance test backs the difference.

The verdict has three possible values: `significant` (the model is ahead and the statistical
test confirms it), `not_significant` (ahead, but it could be chance) and `baseline_ahead` (no
model beat the baseline). The plan asked for a yes/no significance flag; the third value was
added because the real study does contain cases where the baseline wins, and a report must be
able to say so.

## How it works, in five steps

**1. Tokens (`tokenizer.py`).** A network works on numbers, so text is cut into tokens and each
distinct token gets an integer id. RonGPT uses whole words as tokens. Its vocabulary is small
(a few hundred tokens), because it only ever needs the words that study reports use.

**2. One job: predict the next token (`model.py`).** RonGPT is a decoder-only transformer, the
same kind of network as the GPT models, at roughly 2.8 million parameters instead of hundreds of
billions. Given the tokens so far, it outputs a probability for every token in its vocabulary:
how likely is each one to come next? The core mechanism is *attention*: for each position, the
network decides which earlier tokens matter right now and pulls in their information. When it is
about to write the name of the model, it "looks at" the `best =` part of the input.

**3. Training (`train.py`).** The network starts with random numbers and writes nonsense. It is
shown an example, asked for the next token at every position of the report, and told how wrong
it was (the *loss*). Each of its parameters is then nudged slightly in the direction that would
have made it less wrong. This is repeated a few thousand times on batches of 64 examples. The
loss curves saved in `results/llm_loss_*.png` show the error falling.

**4. Training data (`generator.py`).** There is no existing collection of ML-study reports to
learn from, so the examples are synthetic: 60,000 pairs of (stats block, report). Reports are
not picked from a list of finished sentences. They are assembled from small interchangeable
pieces (openers, subjects, verb phrases, domain phrases, comparisons, closers) with at least 15
ways of making each kind of statement, in four voices (neutral, enthusiastic, cautious,
concise), 2 to 4 sentences long, with the facts in varying order and comparisons in both
directions ("X beat Y" and "Y fell short of X"). The combinations multiply, so almost every
training report is worded differently. The scores in the examples are drawn from realistic
ranges for each domain and always agree with the verdict.

**5. Writing (`sample.py`).** To write a report, RonGPT predicts a token, appends it to the
input, and predicts again, until it writes the end token. The next token is *drawn at random*
from the likely candidates rather than always taking the top one, which is why two reports for
the same input are worded differently. Three settings control this: temperature (how adventurous),
top-k and top-p (how many candidates are allowed). They are options in `config.yaml`.

`docs/how-it-works.html` shows one real generation step by step: for each token you can see the
candidates RonGPT considered and which input tokens it was attending to.

## The numbers problem, and the two solutions that were compared

A score such as 0.916 is not a word from a fixed list. Two ways of handling this were built and
measured against each other.

- **(a) Placeholder tokens.** RonGPT never sees or writes digits. It writes `<best_score>` where
  the best model's score belongs and `<base_score>` for the baseline's, and ordinary code swaps
  in the real values afterwards. It only has to learn *where* a number goes.
- **(b) Character-level digits.** Numbers are spelled out one character at a time in the input
  (`#0 #. #9 #1 #6`), and RonGPT must reproduce those characters in its output. It has to learn
  to *copy*, which is much harder for a small network.

## The safety net: every report is fact-checked

A language model can write fluent text that is wrong. Nothing RonGPT writes is shown unless it
passes `src/llm/check.py`:

1. every number in the text is one of the two input scores, character for character
2. the best model's score is actually mentioned
3. the right model and baseline are named, and no others
4. the text states the input's verdict and not a different one

RonGPT gets a few attempts (`llm.sample.attempts`). If none passes, the dashboard shows the
fixed template report for that dataset instead. The template is built by filling computed
numbers into fixed sentences, so it is always correct, just always the same.

## Results

<!-- RESULTS:START (written by `python run.py llm-eval`; do not edit by hand) -->

Not measured yet. Run `python run.py llm-train` and then `python run.py llm-eval`.

<!-- RESULTS:END -->

How to read the tables above:

- *Exact match* is strict: the set of numbers in the report must equal the set of numbers in
  the input. The test inputs use combinations of domain, model, baseline and verdict that never
  appeared in training.
- *Distinct 2-gram ratio* is the number of different two-word sequences divided by all two-word
  sequences in the 20 reports. The fixed template repeats itself 20 times, so its ratio is low
  and its pairwise similarity is exactly 1.
- The point of the comparison: RonGPT's wording should differ from report to report while the
  numbers still match the input.

## What RonGPT can and cannot do

It can:

- write a short, correct, differently-worded report for any stats block of the form above
- handle combinations of domain, model, baseline and verdict it never saw in training
- run on a laptop CPU in a fraction of a second per report

It cannot:

- use a word it was not trained on. Its whole vocabulary comes from `generator.py`
- understand numbers. In variant (a) it never sees them; in variant (b) it copies characters
  without knowing that 0.9 is more than 0.5. Which score is better is decided by the statistics
  code and reaches RonGPT only through the `verdict` field
- reason, explain why a method won, or write about anything else. It has learned the shape of
  one kind of text. It is a demonstration of how language models work, not a general assistant
- be trusted without the fact-check. That is why the check always runs

## How to retrain it

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu   # once

python run.py llm-data      # make the examples (data/llm/*.jsonl, readable text)
python run.py llm-train     # train both variants; loss curves in results/, models in models/
python run.py llm-eval      # fill in the Results section above
python run.py llm-sample    # write reports for your real results
python run.py dashboard     # show them on the website
```

Add `--quick` to any of the first three for a two-minute dry run with a tiny model.

Things to try, all in the `llm:` section of `config.yaml`:

| Setting | What happens if you change it |
|---|---|
| `train.steps` | More steps = lower loss, up to a point. Watch the loss curve flatten. |
| `model.n_layers`, `model.d_model` | A bigger network learns more but trains slower. Keep `d_model` divisible by `n_heads`. |
| `sample.temperature` | Lower = safer and more repetitive. Higher = more varied, more failed fact-checks. |
| `sample.top_k`, `sample.top_p` | Fewer allowed candidates = more predictable text. |
| `use_variant` | Which variant writes the dashboard reports. |
| `train.max_minutes` | Hard time limit per variant, so training always ends. |

To teach RonGPT new phrasings, add them to the lists in `src/llm/generator.py`, then rerun the
commands above. The tests (`pytest -q tests/test_llm.py`) check that every kind of statement
keeps at least 15 phrasings and that no significance phrase belongs to two verdicts.

Trained models are saved in `models/`, which is not in git: they are rebuilt by training, and
with the fixed seed in the config the result is reproducible.
