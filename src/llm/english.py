"""Basic English for RonGPT: an A2-level vocabulary and the ways people say things.

WHY THIS FILE EXISTS
    A language model only "understands" words it has seen used. Before this
    file, RonGPT saw questions built from about 40 fixed templates, so a
    question like "which one was the strongest, I'm confused" was full of
    words it had never met (they became <unk>, an empty slot).

    Here we give it:
      1. A2_WORDS     about 900 everyday words (the CEFR A2 level: what a
                      learner knows after a year or two of English), plus the
                      words this study needs. All of them get their own token.
      2. MEANINGS     families of words and phrases that ask for the same
                      thing ("best" = "top" = "number one" = "who won").
                      Training questions are written with ALL of them, so the
                      model learns they mean the same: it sees "strongest"
                      and "best" lead to the same answer.
      3. FRAMES       the extra words people wrap around a question ("sorry,
                      quick question:", "I'm a student and"). The model learns
                      to look past them to the part that matters.
      4. EVERYDAY     sentences about ordinary life (food, weather, school,
                      family), built from A2 words. RonGPT must notice they are
                      NOT about the study and say so, which forces it to read
                      the words rather than just the sentence shape.
      5. CHAT         small conversation (greetings, "I don't understand",
                      "say it more simply", "who made you", feelings) with
                      natural replies, many wordings each.

    This is the same trick big models rely on, at a tiny scale: meaning comes
    from seeing words used in many different contexts.
"""

from __future__ import annotations

import random

# ------------------------------------------------------------------ 1. vocabulary
# CEFR A1-A2 core words, grouped only to make the list readable.
A2_WORDS = """
a an the this that these those some any every each all both other another no not
i you he she it we they me him her us them my your his its our their mine yours
be am is are was were been being have has had do does did done doing can could will would shall should may might must
what which who whom whose when where why how whatever
and or but so because if then than though although also too very really quite just only even still already yet again
about above across after against along among around at before behind below between by down during for from in inside
into near of off on onto out outside over past since through to toward under until up with within without
yes no ok okay please thanks thank sorry hello hi hey bye goodbye welcome sure maybe perhaps
one two three four five six seven eight nine ten eleven twelve twenty thirty hundred thousand million first second third
last next half once twice number numbers
time times day days week weeks month months year years today tomorrow yesterday now later soon early late morning
evening night hour hours minute minutes second seconds moment always never often sometimes usually ever
man woman men women people person child children boy girl friend friends family mother father mum dad brother sister
teacher student students doctor patient patients worker boss team class school university college job work homework
home house room kitchen garden city town country world place street shop market bank office hospital park station
food water bread rice meat fish fruit apple apples coffee tea milk egg eggs pizza cake breakfast lunch dinner
car bus train bike plane ticket road
money price prices cost costs pay buy sell sold bought cheap expensive rich poor
weather sun rain snow wind hot cold warm cool
book books page pages word words letter story question questions answer answers test tests exam exams lesson
computer computers phone internet website email emails program programs game games file files picture pictures video
music film sport sports football tennis
head eye eyes hand hands heart body health ill sick well tired hungry
thing things way ways part parts kind kinds type types group groups side end start middle top bottom line point
idea ideas problem problems reason reasons result results example examples fact facts information detail details
mistake mistakes chance luck rule rules plan plans list order step steps change changes difference
go goes went gone going come comes came coming get gets got getting give gives gave given make makes made making
take takes took taken know knows knew known think thinks thought see sees saw seen look looks looked looking
want wants wanted need needs needed like likes liked love loves hate try tries tried trying use uses used using
find finds found tell tells told say says said ask asks asked show shows showed shown explain explains explained
mean means meant understand understands understood learn learns learned learnt teach teaches taught
help helps helped work works worked working play plays played playing win wins won winning lose loses lost losing
beat beats start starts started stop stops stopped finish finished begin began read reads write writes wrote written
call called keep kept let put run runs ran feel feels felt hear heard talk talks talked speak spoke
leave left move moved open opened close closed turn turned wait check checked choose chose chosen pick picked
remember forget forgot believe guess agree compare compared measure measured count counted test tested train trained
predict predicts predicted happen happens happened
good better best bad worse worst big bigger biggest small smaller smallest large long short high higher highest
low lower lowest new old young easy easier hard harder difficult simple fast faster slow slower quick quickly right wrong
true false same different important interesting boring great nice fine happy sad angry afraid sure clear strong
stronger strongest weak weaker weakest real fair free full empty possible impossible ready useful useless correct
exactly almost enough more most less least many much few lot lots little whole
well badly fully nearly mostly probably certainly actually basically
robot robots machine machines smart clever stupid funny boy
""".split()

# The study's own words (most are also on the cards, but questions use them too).
STUDY_WORDS = """
model models method methods dataset datasets data experiment experiments study score scores accuracy recall precision
baseline baselines seed seeds split splits fold folds training train validation tuning tuned setting settings
feature features prediction predictions classifier regression classification forest tree trees neighbour neighbours
boosting vector machine logistic linear svm knn ai ml learning algorithm algorithms chart charts dashboard
heart disease cancer diabetes spam house houses bike bikes stock stocks market markets
""".split()

# ------------------------------------------------------------------ 2. meanings
# Each family: words that ask for the same thing. Used to rewrite training
# questions (python) and to read questions on the page (docs/rongpt.js copies
# the important ones into QUESTION_WORDS).
MEANINGS = {
    "best": ["best", "top", "strongest", "number one", "the winner", "greatest", "most accurate", "best performing"],
    "worst": ["worst", "weakest", "last place", "the loser", "least accurate", "worst performing"],
    "explain": ["explain", "tell me about", "describe", "talk about", "help me understand", "teach me about",
                "say something about", "give me information about"],
    "what is": ["what is", "what's", "what exactly is", "what do you mean by", "what does it mean,", "can you define"],
    "how does": ["how does", "how exactly does", "in what way does", "can you show how"],
    "did it work": ["did it work", "was it good", "was it any good", "did it do well", "was it a success",
                    "how well did it do", "was it better than guessing"],
    "why": ["why", "for what reason", "what was the reason", "why exactly", "how come"],
    "please": ["please", "pls", "if you can", "if possible", "when you have time"],
}

# ------------------------------------------------------------------ 3. frames
# {q} is the real question. People rarely ask a bare question.
FRAMES = ["{q}", "{q}", "{q}", "{q}",                       # (most questions stay bare)
          "sorry, {q}", "quick question: {q}", "hi, {q}", "hello! {q}", "ok so {q}", "um, {q}",
          "i am a student. {q}", "i'm new to this. {q}", "my teacher asked me this: {q}", "can you help me? {q}",
          "i want to learn. {q}", "{q} thanks", "{q} please", "{q} i don't understand it", "{q} in simple words",
          "i have a question. {q}", "i was wondering, {q}", "{q} i need it for school", "one more thing: {q}"]

# ------------------------------------------------------------------ 4. everyday sentences
# Built from A2 words; none of them is about the study.
_SUBJECT = ["my brother", "my sister", "my friend", "my teacher", "my dog", "my cat", "my mum", "my dad", "i", "we", "the bus"]
_EVERYDAY = [
    "what should i eat for {meal}", "where can i buy cheap {thing}", "is it going to rain {when}",
    "{who} is late again", "how do i get to the {place}", "what time does the {place} open",
    "can you help me with my {subject} homework", "{who} likes {food}", "do you like {food}",
    "what is your favourite {thing2}", "i lost my {thing}", "how much is a {thing} in the shop",
    "what should i do {when}", "tell me a story about {who}", "how do i make {food}",
    "who is the best {sport} player", "is {food} good for you", "i feel {feeling} {when}",
    "can you write my {subject} essay", "what is the weather like {when}", "how old is the {place}",
]
_FILL = {
    "meal": ["breakfast", "lunch", "dinner"], "when": ["today", "tomorrow", "tonight", "this weekend", "next week"],
    "thing": ["shoes", "a phone", "books", "a bike", "a ticket", "a computer", "a jacket"],
    "thing2": ["colour", "film", "song", "food", "animal", "game"],
    "place": ["station", "park", "hospital", "bank", "museum", "library", "shop", "school"],
    "subject": ["maths", "english", "history", "science", "french", "music"],
    "food": ["pizza", "rice", "fish", "chocolate", "pasta", "apples", "coffee", "cake"],
    "sport": ["football", "tennis", "basketball", "chess"], "feeling": ["tired", "bored", "hungry", "happy", "sad"],
    "who": _SUBJECT,
}


def everyday(rng: random.Random) -> str:
    """One ordinary-life question RonGPT cannot answer (it only knows the study)."""
    s = rng.choice(_EVERYDAY)
    for k, v in _FILL.items():
        while "{" + k + "}" in s:
            s = s.replace("{" + k + "}", rng.choice(v), 1)
    return s


# ------------------------------------------------------------------ 5. chat
# intent: (ways people say it, replies). Replies are RonGPT's own phrases:
# the fact-check accepts them because they are listed here.
CHAT = {
    "greet": (["hi", "hello", "hey", "hi there", "hello there", "good morning", "good afternoon", "good evening",
               "hey rongpt", "hi rongpt", "hiya", "yo", "hello, nice to meet you", "hi, how are you"],
              ["Hello! I'm RonGPT. Ask me anything about the experiment.", "Hi! What would you like to know about the study?",
               "Hey there. I can tell you about the models, the datasets and the results.",
               "Hello. Ask me about any model or dataset in the study.", "Hi! Nice to meet you. What do you want to know?"]),
    "thanks": (["thanks", "thank you", "thanks a lot", "thank you very much", "cheers", "thx", "great, thanks",
                "nice, thank you", "ty", "that helps, thanks", "that was useful", "good answer", "great answer", "good job",
                "well done", "perfect, thanks"],
               ["You're welcome!", "Glad I could help.", "Any time. Ask me something else if you like.",
                "You're welcome. Anything else about the study?", "Happy to help.", "Thanks! I'm glad it was useful."]),
    "bye": (["bye", "goodbye", "see you", "see you later", "that's all", "bye rongpt", "cya", "i have to go now",
             "that's everything, bye", "good night"],
            ["Goodbye!", "See you later.", "Bye! Come back with more questions.", "Take care."]),
    "how_are_you": (["how are you", "how are you doing", "how's it going", "are you ok", "what's up", "how is your day",
                     "are you well", "how do you feel"],
                    ["I'm fine, thanks. I'm a small language model, so I don't really have days. What would you like to know?",
                     "All good. Ask me about the study.", "Doing well! What can I tell you about the experiment?"]),
    "confused": (["i don't understand", "i dont get it", "what do you mean", "that makes no sense", "i'm confused",
                  "can you say it more simply", "say it in easy words", "that is too hard", "too difficult",
                  "explain it like i'm ten", "simpler please", "huh?", "what?"],
                 ["Sorry, let me try again. Ask me about one thing at a time, for example one model or one dataset.",
                  "No problem. Try a short question, like: what is overfitting?",
                  "Sorry about that. Ask me about one model or one dataset and I'll keep it short.",
                  "Let's go step by step. Which model or dataset do you want to know about?"]),
    "what_can_you_do": (["what can you do", "what do you know", "help", "what can i ask you", "what are you for",
                         "what should i ask", "give me ideas", "what questions can i ask", "how do i use you"],
                        ["I can tell you about this experiment: the models, the datasets, the settings and the results. "
                         "For example, ask: which model was the best one?",
                         "Ask me about a model, a dataset, a result or a decision in the study. "
                         "For example: why did you use cross validation?",
                         "I know this study only. Try: what is a baseline? or: why did you use seeds?"]),
    "are_you_human": (["are you human", "are you a robot", "are you real", "are you a person", "are you alive",
                       "are you chatgpt", "are you smart", "are you an ai", "do you think"],
                      ["I'm a small AI, a language model with about two million weights, trained only on this study.",
                       "No, I'm not a person. I'm a small language model that predicts one word piece at a time.",
                       "I'm a tiny AI. I don't think like a person: I predict the next word piece, again and again."]),
    "rude": (["you are stupid", "you're useless", "this is bad", "you are wrong", "wrong answer", "that's wrong",
              "bad answer", "you don't know anything"],
             ["Sorry about that. I'm a small model and I make mistakes. Try asking in a different way.",
              "Fair enough, I'm not perfect. I'm a very small model. Ask me again and I'll try to do better.",
              "Sorry. If the answer looks wrong, check the card under the answer: that is where my facts come from."]),
}

FAMILY_OF = {w: k for k, ws in MEANINGS.items() for w in ws}


def say_differently(q: str, rng: random.Random) -> str:
    """Swap a word or phrase for another one from the same meaning family
    ("best" -> "strongest", "explain" -> "help me understand")."""
    for fam, ws in sorted(MEANINGS.items(), key=lambda kv: -max(len(w) for w in kv[1])):
        for w in sorted(ws, key=len, reverse=True):
            if f" {w} " in f" {q} " and rng.random() < 0.6:
                return f" {q} ".replace(f" {w} ", f" {rng.choice(ws)} ", 1).strip()
    return q


def frame(q: str, rng: random.Random) -> str:
    return rng.choice(FRAMES).format(q=q)


def vocabulary() -> list[str]:
    """Every word the tokenizer must know, so none of them becomes <unk>."""
    out = set(A2_WORDS) | set(STUDY_WORDS)
    for ws in MEANINGS.values():
        for w in ws:
            out |= set(w.replace(",", "").split())
    for vs in _FILL.values():
        for v in vs:
            out |= set(v.split())
    for asks, _ in CHAT.values():
        for a in asks:
            out |= set(a.replace("?", "").replace(",", "").split())
    return sorted(out)
