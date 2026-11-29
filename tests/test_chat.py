"""RonGPT chat (src/llm/chat.py): tokens, training examples and the fact-check.
No training here: a tiny untrained model is enough to test the plumbing."""

import random

import pytest

torch = pytest.importorskip("torch")

from src.llm import chat  # noqa: E402

CARD = "Every experiment is repeated with 2 random seeds (0, 1). The budget is identical for every model."
NAMES = ["random forest", "heart disease", "spam"]


def test_pieces_join_back_to_the_same_text():
    for text in [CARD, "KNN scored 0.836 ± 0.012 on spam; it's 4,000 rows.", "a-b c'd  (x)"]:
        assert chat.join(chat.pieces(text)) == " ".join(text.split())


def test_every_digit_is_its_own_piece():
    assert chat.pieces("0.836") == ["0", ".", "8", "3", "6"]


def test_fact_check_accepts_the_card_and_rejects_inventions():
    assert chat.fact_check("Here is what I know. " + CARD, CARD, NAMES)[0]
    assert not chat.fact_check(CARD + " It scored 0.91.", CARD, NAMES)[0]               # new number
    assert not chat.fact_check(CARD + " The random forest won.", CARD, NAMES)[0]       # name not on the card
    assert not chat.fact_check("Here is what I know.", CARD, NAMES)[0]                 # does not use the card
    assert not chat.fact_check("", None, NAMES)[0]                                     # empty
    assert chat.fact_check("Hello! Ask me anything.", None, NAMES)[0]
    assert not chat.fact_check("I think it was 3.", None, NAMES)[0]                    # no card: no numbers


def test_training_answers_pass_the_fact_check():
    """The examples the model learns from must themselves pass the check,
    or the model would be taught to fail it."""
    K = {"cards": [{"id": "c", "kind": "setup", "title": "Seeds", "keywords": ["seeds"], "text": CARD}],
         "names": {"models": {"random_forest": "Random forest"}, "datasets": ["spam"]}}
    for e in chat.make_examples(K, 30, 140, seed=0):
        assert chat.fact_check(e["a"], e["card"], chat.names_of(K))[0], e


def test_the_kind_of_question_is_read_from_its_words():
    assert chat.question_kind("Why was it changed?") == "why"
    assert chat.question_kind("how does knn work") == "how"
    assert chat.question_kind("did the forest win?") == "yesno"


def test_only_the_answer_is_graded():
    K = {"cards": [{"id": "c", "kind": "setup", "title": "Seeds", "keywords": [], "text": CARD}], "names": {"models": {}, "datasets": []}}
    ex = [{"q": "seeds?", "card": CARD, "a": "Sure. " + CARD}]
    tok = chat.ChatTokenizer.build(K, ex)
    x, y = chat.tensors(ex, tok, 200)
    n_prompt = len(tok.prompt("seeds?", CARD))
    assert (y[0, :n_prompt - 1] == -100).all() and (y[0, n_prompt - 1:] != -100).any()


def test_answers_can_differ():
    random.seed(0)
    K = {"cards": [{"id": "c", "kind": "setup", "title": "Seeds", "keywords": ["seeds"], "text": CARD}], "names": {"models": {}, "datasets": []}}
    answers = {e["a"] for e in chat.make_examples(K, 40, 140, seed=1) if e["card"]}
    assert len(answers) > 10


def test_no_repeat_blocks_exact_three_piece_repeats():
    # written: a b c a b  -> "c" would repeat "a b c"
    assert chat.banned([1, 2, 3, 1, 2], 3) == [3]
    assert chat.banned([1, 2, 3], 3) == []
    assert chat.banned([5], 3) == []


def test_basic_english_words_are_never_unknown():
    """Every A2 word (english.py) has its own token, so a question in plain
    English reaches the model as words, not as <unk> slots."""
    from src.llm import english
    K = {"cards": [{"id": "c", "kind": "setup", "title": "Seeds", "keywords": [], "text": CARD}], "names": {"models": {}, "datasets": []}}
    tok = chat.ChatTokenizer.build(K, [])
    q = "sorry, quick question: which one was the strongest? i don't understand it, my teacher asked me"
    assert chat.UNK not in tok.encode(q)
    assert all(chat.UNK not in tok.encode(" " + w) for w in english.vocabulary())


def test_same_meaning_different_words():
    from src.llm import english
    rng = random.Random(0)
    seen = {english.say_differently("which was best on spam?", rng) for _ in range(60)}
    assert len(seen) > 3                                      # "best" said in several ways
    assert chat.question_kind("how well did it do?") == "yesno"
    assert chat.question_kind("how come you used seeds?") == "why"
