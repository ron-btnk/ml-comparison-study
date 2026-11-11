"""A small language model, trained from scratch, that turns study statistics into short reports.

Files, in the order they are used:
  generator.py   makes the synthetic training examples
  tokenizer.py   text <-> integers (two ways of handling numbers)
  model.py       the transformer
  train.py       builds the dataset and trains
  sample.py      writes a report with a trained model
  check.py       fact-checks a written report against its input
  evaluate.py    measures number accuracy and variety

docs/LLM.md explains all of it in plain language.
"""
