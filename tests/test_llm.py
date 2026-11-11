"""Phase 9 tests: the generator, tokenizer, model, sampling and fact-check.
A tiny untrained model is enough to test the plumbing, so this stays fast."""

import random

import pytest

torch = pytest.importorskip("torch")   # skip these tests if PyTorch is not installed

from src.llm import generator as G  # noqa: E402
from src.llm.check import check_report, numbers_exact  # noqa: E402
from src.llm.evaluate import ngram_ratio, pairwise_similarity, real_block, template_words, variety  # noqa: E402
from src.llm.model import GPT, GPTConfig  # noqa: E402
from src.llm.sample import generate, next_token_distribution  # noqa: E402
from src.llm.tokenizer import Tokenizer, detokenize  # noqa: E402
from src.llm.train import to_tensors  # noqa: E402

BLOCK = {"domain": "medical", "best_model": "random forest", "best_score": "0.916",
         "baseline": "majority", "baseline_score": "0.500", "verdict": "significant"}
GOOD = ("in the medical domain , random forest beat the majority baseline , 0.916 to 0.500 . "
        "the difference is statistically significant .").split()


# ------------------------------------------------------------------ generator
def test_every_kind_of_statement_has_at_least_15_phrasings():
    for pool in (G.WINNER, G.BASELINE, G.COMPARE_MODEL_AHEAD, G.COMPARE_BASELINE_AHEAD):
        assert len(set(pool)) >= 15
    for verdict in G.VERDICTS:
        assert len(set(G.SIGNIFICANCE[verdict])) >= 15
        assert sum(len(v) for v in G.CLOSERS[verdict].values()) >= 15


def test_significance_phrases_never_belong_to_two_verdicts():
    """check.py relies on this to catch a report that states the wrong verdict."""
    tok_lists = {v: [p.split() for p in ps] for v, ps in G.SIGNIFICANCE.items()}
    for v, phrases in tok_lists.items():
        for phrase in phrases:
            for other, others in tok_lists.items():
                if other != v:
                    assert not any(check_report.__globals__["_contains"](phrase, " ".join(o)) for o in others), phrase


def test_test_combinations_are_never_seen_in_training():
    seen, held_out = G.split_combinations(0.15, seed=0)
    assert not set(seen) & set(held_out)
    assert len(seen) + len(held_out) == 5 * 7 * 4 * 3
    train_blocks = {(e["block"]["domain"], e["block"]["best_model"], e["block"]["baseline"], e["block"]["verdict"])
                    for e in G.make_examples(seen, 2000, 1)}
    assert not train_blocks & set(held_out)


def test_scores_agree_with_the_verdict():
    rng = random.Random(0)
    num = lambda s: float(s.replace(",", ""))  # noqa: E731
    for combo in G.all_combinations():
        b = G.make_block(combo, rng)
        best, base = num(b["best_score"]), num(b["baseline_score"])
        assert best != base
        if base >= 1.5:   # an error measured in dollars or bikes: lower is better
            assert (best < base) == (combo[3] != "baseline_ahead"), b
        elif combo[0] in ("medical", "next-day markets", "long-term markets"):   # only higher-is-better metrics
            assert (best > base) == (combo[3] != "baseline_ahead"), b


def test_reports_vary_in_length_voice_and_wording():
    examples = G.make_examples(G.all_combinations(), 3000, seed=0)
    assert {e["n_sentences"] for e in examples} == {2, 3, 4}
    assert {e["voice"] for e in examples} == set(G.VOICES)
    assert len({e["text"] for e in examples}) > 2900          # almost no exact repeats
    assert G.make_examples(G.all_combinations(), 50, seed=3) == G.make_examples(G.all_combinations(), 50, seed=3)


# ------------------------------------------------------------------ tokenizer
@pytest.mark.parametrize("variant", ["placeholder", "digits"])
def test_tokenizer_round_trip_and_generator_output_passes_the_fact_check(variant):
    tok = Tokenizer()
    for e in G.make_examples(G.all_combinations(), 400, seed=1):
        ids, start = tok.encode_example(e, variant)
        words = tok.to_words(ids[start:], e["block"])
        assert words == G.fill_scores(e["text"], e["block"]).split()
        assert check_report(words, e["block"]) == (True, [])
        assert numbers_exact(words, e["block"])


def test_digit_variant_spells_numbers_and_placeholder_variant_hides_them():
    tok = Tokenizer()
    digits = tok.prompt_tokens(BLOCK, "digits")
    assert ["#0", "#.", "#9", "#1", "#6"] == digits[digits.index("best_score") + 2: digits.index("best_score") + 7]
    hidden = tok.prompt_tokens(BLOCK, "placeholder")
    assert G.BEST in hidden and not any(t.startswith("#") for t in hidden)


def test_detokenize_makes_normal_sentences():
    assert detokenize(GOOD) == ("In the medical domain, random forest beat the majority baseline, 0.916 to 0.500. "
                                "The difference is statistically significant.")


# ---------------------------------------------------------------- fact-check
def test_fact_check_accepts_a_correct_report():
    assert check_report(GOOD, BLOCK) == (True, [])


@pytest.mark.parametrize("change, reason", [
    (("0.916", "0.961"), "numbers not in the input"),                 # one digit swapped
    (("random forest", "decision tree"), "best model is not named"),  # wrong model
    (("majority baseline", "random baseline"), "baseline is not named"),
    (("is statistically significant", "is not statistically significant"), "verdict"),
])
def test_fact_check_catches_each_kind_of_error(change, reason):
    bad = " ".join(GOOD).replace(*change).split()
    ok, problems = check_report(bad, BLOCK)
    assert not ok and any(reason in p for p in problems), problems


def test_random_forest_is_not_mistaken_for_the_random_baseline():
    assert check_report(GOOD, BLOCK)[0]                                # "random forest" + "majority baseline"
    swapped = dict(BLOCK, baseline="random")
    assert not check_report(GOOD, swapped)[0]                          # the random baseline is NOT named


# --------------------------------------------------------- model and sampling
def tiny_model(tok):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=len(tok), block_size=160, n_layers=1, n_heads=2, d_model=32, dropout=0.0)).eval()


def test_model_cannot_look_ahead():
    """Changing a LATER token must not change the prediction at an EARLIER position."""
    tok = Tokenizer()
    model = tiny_model(tok)
    a = torch.randint(0, len(tok), (1, 20))
    b = a.clone()
    b[0, 15] = (b[0, 15] + 1) % len(tok)
    out_a, out_b = model(a)[0], model(b)[0]
    assert torch.allclose(out_a[0, :15], out_b[0, :15], atol=1e-5)
    assert not torch.allclose(out_a[0, 15:], out_b[0, 15:])


def test_recorded_attention_matches_the_fast_path_and_sums_to_one():
    tok = Tokenizer()
    model = tiny_model(tok)
    ids = torch.randint(0, len(tok), (1, 12))
    fast = model(ids)[0]
    model.keep_attention(True)
    slow = model(ids)[0]
    weights = model.blocks[-1].attention.last_attention
    assert torch.allclose(fast, slow, atol=1e-4)
    assert torch.allclose(weights.sum(-1), torch.ones(1, 12), atol=1e-5)
    assert float(weights[0, 3, 4:].detach().abs().sum()) == 0.0                 # position 3 sees nothing after itself


def test_loss_ignores_the_stats_block():
    tok = Tokenizer()
    example = G.make_examples(G.all_combinations(), 1, seed=0)
    x, y = to_tensors(example, tok, "placeholder", 160)
    _, start = tok.encode_example(example[0], "placeholder")
    assert (y[0, : start - 1] == -100).all() and y[0, start - 1] != -100
    assert int((y[0] != -100).sum()) == len(example[0]["text"].split()) + 1     # the report words plus <eos>


def test_sampling_dials():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])
    assert int((next_token_distribution(logits, 1.0, top_k=2, top_p=1.0) > 0).sum()) == 2
    assert int((next_token_distribution(logits, 1.0, top_k=0, top_p=0.5) > 0).sum()) == 1
    cold = next_token_distribution(logits, 0.2, 0, 1.0)
    hot = next_token_distribution(logits, 2.0, 0, 1.0)
    assert cold[0] > hot[0]                                            # low temperature sharpens
    assert abs(float(next_token_distribution(logits, 0.8, 3, 0.9).sum()) - 1) < 1e-6


def test_generation_is_repeatable_and_an_untrained_model_fails_the_fact_check():
    tok = Tokenizer()
    model = tiny_model(tok)
    run = lambda: generate(model, tok, BLOCK, "placeholder", 0.8, 40, 0.95, 30,  # noqa: E731
                           torch.Generator().manual_seed(1), trace=True)
    first, second = run(), run()
    assert first["text"] == second["text"]
    assert not first["verified"]                    # random weights write nonsense, and the check says so
    assert len(first["trace"]["steps"]) >= 1 and first["trace"]["prompt"][0] == "<bos>"


# -------------------------------------------------------------------- metrics
def test_variety_metrics():
    same = [GOOD] * 5
    assert variety(same)["distinct_outputs"] == 1 and pairwise_similarity(same) == 1.0
    different = [["a", "b", "c"], ["d", "e", "f"]]
    assert ngram_ratio(different, 2) == 1.0 and pairwise_similarity(different) == 0.0
    assert ngram_ratio(same, 2) < 0.25


def test_template_and_real_block():
    assert check_report(template_words(BLOCK), BLOCK)[0]
    comparison = {"significant": False, "model_is_better": False, "best_model": "knn", "best_model_mean": 0.5123,
                  "best_baseline": "always_up", "best_baseline_mean": 0.5341}
    block = real_block("next-day markets", comparison, {"knn": "K-nearest neighbours"})
    assert block == {"domain": "next-day markets", "best_model": "k-nearest neighbours", "best_score": "0.512",
                     "baseline": "always-up", "baseline_score": "0.534", "verdict": "baseline_ahead"}
    Tokenizer().encode_prompt(block, "digits")      # every word of a real block is in the vocabulary
