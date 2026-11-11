"""Synthetic training data: (stats block -> short report) pairs.

There is no real collection of "ML study reports" to learn from, so we make
one. Each example pairs a small block of facts with a 2-4 sentence report
that states exactly those facts.

HOW VARIETY IS CREATED
    A report is never picked from a list of finished sentences. It is
    ASSEMBLED from small interchangeable pieces:

        opener  +  subject  +  verb phrase  +  domain phrase  +  score phrase

    Each kind of piece has many options, and the options multiply: 16 ways to
    say who won x 3 ways to name the model x 8 ways to name the domain x
    openers ... gives thousands of versions of one statement. On top of that
    the generator randomly varies:
      * the number of sentences (2, 3 or 4)
      * which fact comes first (winner, baseline, or a direct comparison)
      * the comparison's direction ("X beat Y" or "Y fell short of X")
      * the voice (neutral, enthusiastic, cautious, concise)

HOW TEXT IS WRITTEN HERE
    Everything is lower case with a space around every punctuation mark
    ("random forest led at <best> ."). That makes splitting text into tokens
    trivial. tokenizer.py turns it back into normal-looking sentences.

    Scores are not written into the pieces. The slots {S} (best model's
    score) and {T} (baseline's score) are filled in later, either with the
    placeholder tokens <best_score> / <base_score> (variant a) or with the
    actual digits (variant b).
"""

from __future__ import annotations

import itertools
import random

# ------------------------------------------------------------------ the facts
DOMAINS = ["medical", "day-to-day", "games", "next-day markets", "long-term markets"]
MODELS = ["linear regression", "logistic regression", "k-nearest neighbours", "support vector machine",
          "decision tree", "random forest", "gradient boosting"]
BASELINES = ["majority", "random", "same-as-yesterday", "always-up"]
# Three possible outcomes of "best model vs best baseline":
VERDICTS = ["significant",        # the model is ahead and the test confirms it
            "not_significant",    # the model is ahead, but it could be chance
            "baseline_ahead"]     # the baseline scored better than every model
VOICES = ["neutral", "enthusiastic", "cautious", "concise"]

BEST, BASE = "<best_score>", "<base_score>"   # placeholder tokens

# ---------------------------------------------------------------- small pieces
MODEL_FORMS = ["{m}", "the {m} model", "the {m} method"]
BASELINE_FORMS = ["{b} baseline", "{b} rule", "{b} benchmark", "{b} strategy"]
DOMAIN_FORMS = ["in the {d} domain", "on the {d} tasks", "across the {d} datasets", "for the {d} problems",
                "among the {d} experiments", "in the {d} track", "within the {d} group", "on the {d} side"]

# Optional sentence openers. "" means "no opener". Each voice has its own flavour.
OPENERS = {
    "neutral": ["", "", "", "in this run ,", "overall ,", "here ,", "on balance ,", "as expected ,"],
    "enthusiastic": ["", "impressively ,", "good news :", "clearly ,", "notably ,", "pleasingly ,", "interestingly ,"],
    "cautious": ["", "as far as this run shows ,", "tentatively ,", "on this evidence ,", "somewhat surprisingly ,",
                 "it appears that", "with the usual caveats ,", "in this run at least ,"],
    "concise": ["", "", "", "in short ,"],
}

# ---- WINNER: which model was best, and its score. {M} model, {D} domain, {S} score.
WINNER = [
    "{M} came out on top {D} with a score of {S}",
    "{M} was the best model {D} , scoring {S}",
    "{M} led the models {D} at {S}",
    "the top-performing model {D} was {M} , at {S}",
    "{M} ranked first among the models {D} with {S}",
    "the best model result {D} came from {M} ( {S} )",
    "{M} took first place among the models {D} , reaching {S}",
    "{M} posted the strongest model score {D} : {S}",
    "with {S} , {M} was the leading model {D}",
    "first place among the models {D} went to {M} , which scored {S}",
    "{M} finished ahead of the other models {D} with {S}",
    "{M} achieved {S} , the best of any model {D}",
    "no model did better {D} than {M} , which reached {S}",
    "{M} headed the model leaderboard {D} at {S}",
    "the strongest model {D} was {M} , with {S}",
    "{M} topped the model table {D} , scoring {S}",
]
WINNER_CONCISE = ["best model {D} : {M} , {S}", "top model {D} : {M} at {S}", "{M} best {D} ( {S} )"]

# ---- BASELINE: the best baseline and its score. {B} baseline phrase, {T} its score.
BASELINE = [
    "the {B} scored {T}",
    "the best baseline , the {B} , managed {T}",
    "by comparison , the {B} reached {T}",
    "the {B} came in at {T}",
    "the reference point was the {B} at {T}",
    "against that , the {B} stood at {T}",
    "the {B} , for reference , scored {T}",
    "the strongest baseline was the {B} with {T}",
    "the {B} posted {T}",
    "the simple {B} got {T}",
    "without any learning , the {B} reached {T}",
    "the {B} recorded {T}",
    "the bar to clear was {T} , set by the {B}",
    "{T} was the score of the {B}",
    "as a yardstick , the {B} achieved {T}",
    "the {B} finished on {T}",
]
BASELINE_CONCISE = ["baseline : the {B} , {T}", "best baseline : the {B} at {T}", "the {B} : {T}"]

# ---- COMPARISON: both scores in one clause. Half of them put the model first
# ("X beat Y"), half put the baseline first ("Y fell short of X").
COMPARE_MODEL_AHEAD = [
    "{M} beat the {B} , {S} to {T}",
    "the {B} fell short of {M} , {T} against {S}",
    "{M} outperformed the {B} ( {S} versus {T} )",
    "{M} finished ahead of the {B} , {S} compared with {T}",
    "the {B} trailed {M} , {T} to {S}",
    "{M} , at {S} , was ahead of the {B} at {T}",
    "with {S} against {T} , {M} had the edge over the {B}",
    "the {B} could not match {M} : {T} versus {S}",
    "{M} stayed in front of the {B} , {S} to {T}",
    "compared with the {B} at {T} , {M} did better with {S}",
    "{M} cleared the bar set by the {B} , {S} against {T}",
    "the {B} lost out to {M} , {T} to {S}",
    "{M} edged past the {B} , {S} versus {T}",
    "{M} came out ahead of the {B} with {S} against {T}",
    "at {S} , {M} improved on the {B} , which scored {T}",
    "the {B} was behind {M} , at {T} versus {S}",
]
COMPARE_BASELINE_AHEAD = [
    "{M} did not beat the {B} , {S} to {T}",
    "the {B} stayed ahead of {M} , {T} against {S}",
    "{M} fell short of the {B} ( {S} versus {T} )",
    "the {B} held off {M} , {T} to {S}",
    "{M} could not match the {B} : {S} versus {T}",
    "even the best model , {M} , trailed the {B} , {S} to {T}",
    "the {B} at {T} was not beaten by {M} at {S}",
    "{M} lost out to the {B} , {S} against {T}",
    "with {T} against {S} , the {B} kept the edge over {M}",
    "{M} finished behind the {B} , {S} compared with {T}",
    "the {B} did better than {M} , {T} versus {S}",
    "{M} failed to clear the bar set by the {B} , {S} against {T}",
    "no model overtook the {B} ; {M} came closest with {S} against {T}",
    "the {B} remained in front of {M} , {T} to {S}",
    "at {S} , {M} was still behind the {B} , which scored {T}",
    "the {B} proved hard to beat : {T} against {S} for {M}",
]

# ---- SIGNIFICANCE: one list per verdict. A report must use a phrase from the
# list of ITS verdict; check.py uses these same lists to catch a report that
# states the wrong verdict.
SIGNIFICANCE = {
    "significant": [
        "the difference is statistically significant",
        "that gap is statistically significant",
        "the advantage holds up as statistically significant",
        "statistically , the difference is significant",
        "the test confirms the difference as significant",
        "this margin passed the significance test",
        "the lead is statistically significant",
        "the result is significant after the statistical test",
        "the gap is large enough to be statistically significant",
        "the significance test backs the difference",
        "the improvement counts as statistically significant",
        "that edge is statistically reliable",
        "the difference survives the significance test",
        "the statistical test found the gap significant",
        "it is a statistically significant difference",
        "the margin is significant rather than noise",
    ],
    "not_significant": [
        "the difference is not statistically significant",
        "that gap is not statistically significant",
        "the advantage does not reach statistical significance",
        "statistically , the difference is not significant",
        "the test does not confirm the difference",
        "this margin did not pass the significance test",
        "the lead is not statistically significant",
        "the gap could be chance",
        "the difference may be down to noise",
        "the significance test does not back the difference",
        "the improvement does not count as statistically significant",
        "that edge is not statistically reliable",
        "the difference does not survive the significance test",
        "the statistical test found the gap not significant",
        "it is not a statistically significant difference",
        "the margin is within what chance could produce",
    ],
    "baseline_ahead": [
        "no model showed a significant advantage",
        "there is no significant improvement over the baseline",
        "the model has no statistically significant edge",
        "nothing here beat the baseline significantly",
        "the significance test finds no advantage for the model",
        "no significant gain over the baseline was found",
        "the baseline was not beaten , significantly or otherwise",
        "there is no statistical evidence that the model is better",
        "the test shows no significant advantage for learning",
        "learning brought no significant benefit here",
        "the model result is not a significant improvement",
        "there is no statistically significant lead for any model",
        "the data give no significant edge to the model",
        "a significant win over the baseline is absent",
        "the model cannot claim a significant advantage",
        "no model earned a statistically significant win",
    ],
}
SIGNIFICANCE_LEADS = ["", "", "", "importantly ,", "crucially ,", "in statistical terms ,", "according to the test ,",
                      "after correction ,", "note that"]

# ---- CLOSERS: an optional last sentence. Chosen by verdict AND voice, which
# is where the four voices differ most.
CLOSERS = {
    "significant": {
        "neutral": ["the model has learned something real", "learning helped here",
                    "the model adds value beyond the baseline", "this counts as a genuine result",
                    "the baseline was clearly beaten"],
        "enthusiastic": ["a clear win for learning", "that is a strong showing", "an excellent result for the model",
                         "the model truly earned its place", "this is exactly what a real effect looks like",
                         "a convincing victory over the baseline"],
        "cautious": ["even so , it is one study on a few datasets", "this should still be confirmed on new data",
                     "the size of the benefit remains uncertain", "it would be wise to replicate this before relying on it",
                     "a significant result is not yet a guarantee"],
        "concise": ["a real effect", "a clear win"],
    },
    "not_significant": {
        "neutral": ["more data would be needed to settle it", "the result should be read as inconclusive",
                    "the comparison remains open", "this is not evidence that the model is better",
                    "no conclusion can be drawn yet"],
        "enthusiastic": ["promising , though not proven", "an encouraging sign , but not yet proof",
                         "there may well be something here worth a closer look", "a hopeful hint rather than a result",
                         "worth following up with more data", "the model looks good , even if the case is not closed"],
        "cautious": ["so no firm conclusion should be drawn", "it would be unwise to read much into it",
                     "the apparent lead should not be trusted yet", "treat the ranking as provisional",
                     "the honest reading is that we do not know"],
        "concise": ["inconclusive", "not proven"],
    },
    "baseline_ahead": {
        "neutral": ["that is the honest result", "the baseline remains the one to beat",
                    "no learning method earned its keep here", "the simple rule was enough",
                    "the models did not add value here"],
        "enthusiastic": ["a useful reminder of how strong simple baselines are",
                         "a striking result for such a simple rule", "the baseline deserves real credit",
                         "an instructive outcome all the same", "simple turned out to be remarkably good",
                         "the humble baseline stole the show"],
        "cautious": ["so caution is warranted before trusting any model here", "there is no case for the model here",
                     "the models should not be used on this evidence", "any apparent skill should be doubted",
                     "nothing here justifies preferring a model"],
        "concise": ["no win for the models", "baseline holds"],
    },
}

# ---- FILLERS: true statements about how the study was run. They pad a
# 4-sentence report without adding facts that would need checking.
FILLERS = [
    "scores are averages over several random seeds",
    "every model had the same tuning budget",
    "all methods were tested on the same data splits",
    "the score is the mean of repeated runs",
    "the baseline involves no learning at all",
    "settings were chosen by cross-validation",
    "the test data were never used for tuning",
    "the same procedure was applied to every method",
    "each figure is an average over repeated experiments",
    "the comparison follows the plan fixed before any results",
]


def all_pieces() -> list[str]:
    """Every string the generator can emit. The tokenizer builds its vocabulary from this."""
    out = DOMAINS + MODELS + BASELINES + MODEL_FORMS + BASELINE_FORMS + DOMAIN_FORMS
    out += WINNER + WINNER_CONCISE + BASELINE + BASELINE_CONCISE + COMPARE_MODEL_AHEAD + COMPARE_BASELINE_AHEAD
    out += SIGNIFICANCE_LEADS + FILLERS
    for group in OPENERS.values():
        out += group
    for group in SIGNIFICANCE.values():
        out += group
    for by_voice in CLOSERS.values():
        for group in by_voice.values():
            out += group
    return out


# --------------------------------------------------------------- stat blocks
def all_combinations() -> list[tuple[str, str, str, str]]:
    """Every (domain, model, baseline, verdict) combination: 5 x 7 x 4 x 3 = 420."""
    return list(itertools.product(DOMAINS, MODELS, BASELINES, VERDICTS))


def split_combinations(holdout_fraction: float, seed: int):
    """Set some combinations aside for the test set. The model never sees a
    held-out combination during training, so the test measures whether it can
    handle a NEW mix of domain, model, baseline and verdict."""
    combos = all_combinations()
    random.Random(seed).shuffle(combos)
    n_test = int(len(combos) * holdout_fraction)
    return combos[n_test:], combos[:n_test]


# Realistic score ranges. Each domain has the kinds of metric the real study
# reports there, with the range a no-learning baseline typically scores in and
# how far ahead a model typically is. A training example then looks like a
# result the study could really produce, and the two numbers always agree
# with the verdict (a model that "beat" the baseline has the better score).
#
#   higher   True = higher is better (accuracy), False = lower is better (error)
#   base     range of the baseline's score
#   clear    how much better the model is when the gap is significant
#   slight   how much better (or worse) when the gap is small
#   For "higher" metrics the gaps are added; for errors they are a fraction
#   of the baseline's error.
PROFILES = {
    "medical": [
        {"higher": True, "base": (0.45, 0.58), "clear": (0.20, 0.42), "slight": (0.004, 0.05)},      # ROC-AUC, recall
    ],
    "day-to-day": [
        {"higher": False, "base": (95000, 175000), "clear": (0.30, 0.60), "slight": (0.01, 0.07)},   # house-price error in dollars
        {"higher": False, "base": (1100, 2900), "clear": (0.15, 0.55), "slight": (0.01, 0.07)},      # bike-demand error
        {"higher": True, "base": (0.38, 0.62), "clear": (0.20, 0.36), "slight": (0.004, 0.05)},      # spam F1
    ],
    "games": [
        {"higher": True, "base": (0.33, 0.66), "clear": (0.15, 0.33), "slight": (0.004, 0.05)},      # accuracy
        {"higher": False, "base": (0.25, 0.45), "clear": (0.35, 0.70), "slight": (0.01, 0.08)},      # landing-point error
    ],
    "next-day markets": [
        {"higher": True, "base": (0.49, 0.545), "clear": (0.02, 0.05), "slight": (0.001, 0.015)},    # accuracy near a coin flip
        {"higher": True, "base": (-0.06, 0.24), "clear": (0.04, 0.12), "slight": (0.002, 0.03)},     # yearly return after costs
    ],
    "long-term markets": [
        {"higher": True, "base": (0.54, 0.68), "clear": (0.06, 0.16), "slight": (0.004, 0.05)},      # accuracy
        {"higher": True, "base": (0.02, 0.16), "clear": (0.03, 0.09), "slight": (0.002, 0.02)},      # yearly return after costs
    ],
}


def show(x: float) -> str:
    """Round a score for display, exactly as the real study does
    (mlstudy/results.py: fmt): 114,116 / 990.1 / 0.916."""
    a = abs(x)
    return f"{x:,.0f}" if a >= 1000 else f"{x:.1f}" if a >= 100 else f"{x:.3f}"


def make_block(combo, rng: random.Random) -> dict:
    """A stats block for one (domain, model, baseline, verdict) combination,
    with a realistic pair of scores that agrees with the verdict."""
    domain, model, baseline, verdict = combo
    profile = rng.choice(PROFILES[domain])
    while True:
        base = rng.uniform(*profile["base"])
        gap = rng.uniform(*profile["clear" if verdict == "significant" else "slight"])
        # +1: the model is better. -1: the baseline is better.
        side = -1 if verdict == "baseline_ahead" else 1
        if profile["higher"]:
            best = base + side * gap                 # better = higher
            if profile["base"][1] <= 1.0:
                best = min(best, 0.999)              # a score out of 1 cannot exceed 1
        else:
            best = base * (1 - side * gap)           # better = lower error
        best_text, base_text = show(best), show(base)
        if best_text != base_text:                   # after rounding the two must still differ
            break
    return {"domain": domain, "best_model": model, "best_score": best_text,
            "baseline": baseline, "baseline_score": base_text, "verdict": verdict}


# ---------------------------------------------------------------- the writer
def _clean(text: str) -> str:
    """Collapse double spaces left behind by an empty optional piece."""
    return " ".join(text.split())


def write_report(block: dict, rng: random.Random) -> dict:
    """Assemble one report for `block`. Returns the text (with {S}/{T} still
    as placeholders) and the choices made, which are useful for analysis."""
    verdict = block["verdict"]
    voice = rng.choice(VOICES)
    M = rng.choice(MODEL_FORMS).format(m=block["best_model"])
    B = rng.choice(BASELINE_FORMS).format(b=block["baseline"])
    D = rng.choice(DOMAIN_FORMS).format(d=block["domain"])
    fill = {"M": M, "B": B, "S": BEST, "T": BASE}
    concise = voice == "concise"

    def winner(with_domain: bool) -> str:
        pool = WINNER_CONCISE if concise and rng.random() < 0.6 else WINNER
        return _clean(rng.choice(pool).format(D=D if with_domain else "", **fill))

    def baseline() -> str:
        pool = BASELINE_CONCISE if concise and rng.random() < 0.6 else BASELINE
        return rng.choice(pool).format(**fill)

    def compare() -> str:
        pool = COMPARE_BASELINE_AHEAD if verdict == "baseline_ahead" else COMPARE_MODEL_AHEAD
        return rng.choice(pool).format(**fill)

    def significance() -> str:
        lead = "" if concise else rng.choice(SIGNIFICANCE_LEADS)
        return _clean(f"{lead} {rng.choice(SIGNIFICANCE[verdict])}")

    def closer() -> str:
        return rng.choice(CLOSERS[verdict][voice])

    # How many sentences? Concise reports are short more often.
    n = rng.choices([2, 3, 4], weights=[6, 3, 1] if concise else [3, 4, 3])[0]

    # Which fact comes first? The first sentence also names the domain.
    if n == 2:
        # Two sentences: both scores must fit into the first one.
        sentences = [f"{D} , {compare()}", significance()]
    else:
        order = rng.choice(["winner_first", "baseline_first", "compare_first"])
        if order == "winner_first":
            sentences = [winner(True), baseline(), significance()]
        elif order == "baseline_first":
            sentences = [f"{D} , {baseline()}", winner(False), significance()]
        else:
            sentences = [f"{D} , {compare()}", significance(), closer()]
        if n == 4:
            # The fourth sentence is a closing remark or a note on method,
            # placed last or (for method notes) somewhere in the middle.
            if order == "compare_first" or rng.random() < 0.4:
                sentences.insert(rng.randint(1, len(sentences)), rng.choice(FILLERS))
            else:
                sentences.append(closer())

    opener = rng.choice(OPENERS[voice])
    sentences[0] = _clean(f"{opener} {sentences[0]}")
    text = " . ".join(sentences) + " ."
    return {"text": text, "voice": voice, "n_sentences": len(sentences)}


def fill_scores(text: str, block: dict) -> str:
    """Replace the placeholder tokens by the block's real numbers."""
    return text.replace(BEST, block["best_score"]).replace(BASE, block["baseline_score"])


def make_examples(combos, n: int, seed: int) -> list[dict]:
    """n examples, each a block drawn from `combos` plus one report for it."""
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        block = make_block(rng.choice(combos), rng)
        report = write_report(block, rng)
        examples.append({"block": block, **report})
    return examples
