"""Fact-check a generated report against the stats block it was written from.

A language model can produce fluent text that is wrong. So nothing it writes
is shown unless it passes every check below; otherwise the dashboard falls
back to the fixed template report.

  1. numbers   every number in the text is one of the block's two scores,
               character for character
  2. scores    the best model's score is actually mentioned
  3. names     the right model and baseline are named, and no other model or
               baseline is
  4. verdict   the text uses a significance phrase belonging to the block's
               verdict, and none belonging to a different verdict

Check 4 works because the model can only write words it learned from the
generator, whose significance phrases are known lists.
"""

from __future__ import annotations

from mlstudy.report import normalise, numbers_in

from .generator import BASELINE_FORMS, BASELINES, MODELS, SIGNIFICANCE

# A baseline is always written with a noun after it ("majority baseline",
# "random rule"). Searching for name + noun avoids mistaking the "random" in
# "random forest" for the random baseline.
BASELINE_NOUNS = [form.split()[-1] for form in BASELINE_FORMS]


def _names_baseline(words: list[str], baseline: str) -> bool:
    return any(_contains(words, f"{baseline} {noun}") for noun in BASELINE_NOUNS)



def _contains(words: list[str], phrase: str) -> bool:
    """Does the word list contain the phrase as a run of whole words?"""
    target = phrase.split()
    n = len(target)
    return any(words[i:i + n] == target for i in range(len(words) - n + 1))


def check_report(words: list[str], block: dict) -> tuple[bool, list[str]]:
    """`words` is the report as lower-case words with numbers already filled in.
    Returns (passed, list of reasons it failed)."""
    problems = []
    text = " ".join(words)

    allowed = {normalise(block["best_score"]), normalise(block["baseline_score"])}
    found = numbers_in(text)
    wrong = [n for n in found if n not in allowed]
    if wrong:
        problems.append(f"numbers not in the input: {', '.join(wrong)}")
    if normalise(block["best_score"]) not in found:
        problems.append("the best model's score is missing")

    if not _contains(words, block["best_model"]):
        problems.append("the best model is not named")
    if not _names_baseline(words, block["baseline"]):
        problems.append("the baseline is not named")
    # "regression" alone would match both linear and logistic regression, so
    # other names are searched as whole phrases.
    others = [m for m in MODELS if m != block["best_model"] and _contains(words, m)]
    others += [b for b in BASELINES if b != block["baseline"] and _names_baseline(words, b)]
    if others:
        problems.append(f"names that are not in the input: {', '.join(others)}")

    right = any(_contains(words, p) for p in SIGNIFICANCE[block["verdict"]])
    wrong_verdict = [v for v, phrases in SIGNIFICANCE.items() if v != block["verdict"]
                     and any(_contains(words, p) for p in phrases)]
    if not right:
        problems.append("no statement of the correct verdict")
    if wrong_verdict:
        problems.append(f"states a different verdict ({', '.join(wrong_verdict)})")
    return not problems, problems


def numbers_exact(words: list[str], block: dict) -> bool:
    """The strict number score used in the evaluation: the set of numbers in
    the text is exactly the set of the block's two scores."""
    found = set(numbers_in(" ".join(words)))
    return found == {normalise(block["best_score"]), normalise(block["baseline_score"])}
