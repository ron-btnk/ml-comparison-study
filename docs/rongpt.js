/* Ask RonGPT: answer a question about the experiment from the knowledge base.

   HOW AN ANSWER IS FOUND (this is "retrieval", the part that keeps answers true)

     question
        |  1. normalise     lower-case, expand nicknames ("knn" -> "k nearest neighbours")
        |  2. spot names    which datasets / methods does the question mention?
        |  3. score cards   every knowledge card gets points for each question
        |                   word it contains; rare words count more than common
        |                   ones, and a word in a card's keywords counts more
        |                   than one in its text
        |  4. apply names   a card about a different dataset or method than the
        |                   one asked about is pushed down
        v
     best card(s)  ->  the answer. If nothing scores well enough, RonGPT says
                       it does not know instead of guessing.

   The cards come from data/knowledge.js, which Python builds from the computed
   statistics (mlstudy/knowledge.py). Nothing here invents or changes a number.

   The file has two parts: the engine (works in a browser and in Node, so it
   can be tested) and the page (only runs in a browser).
*/
"use strict";

// ====================================================================== engine
function createEngine(K) {
  // Words too common to say anything about what is being asked.
  const STOP = new Set(("a an the of on in at to for from by with and or is are was were be been do does did it its this that " +
    "these those i you me my we our your what which who whom how when where there here can could would should will " +
    "about into than then so as if not no yes please tell show give get got have has had any some all each every " +
    "much many more most very just also s t use used using there their them " +
    // Everyday words people wrap around a question ("sorry, quick question: ...",
    // "i'm a student, i need it for school"). They say nothing about WHICH card.
    // The same wrappers are in src/llm/english.py (FRAMES), so the model learned them too.
    "sorry quick question questions hi hello hey ok okay um student new m teacher asked ask help want learn " +
    "thanks thank understand don dont get simple simply easy words wondering need school one thing really exactly " +
    "maybe like think something mean meant " +
    // Texting spellings.
    "u ur r ya whats wats wat whos hows pls plz thx im ive dunno gonna wanna kinda").split(" "));

  // Nicknames and other spellings people use, mapped to the words on the cards.
  const SYNONYMS = [
    [/\bknn\b|\bk[- ]?nn\b|nearest neighbou?rs?/g, "k nearest neighbours knn"],
    [/\bsvms?\b|support vector( machines?)?/g, "support vector machine svm"],
    [/\brf\b|random forests?/g, "random forest random_forest"],
    [/\bxgboost\b|\bxgb\b|\bgbm\b|\bboosting\b|gradient boost(ing|ed)?/g, "gradient boosting gradient_boosting"],
    [/\blog(istic)?[- ]?reg(ression)?\b/g, "logistic regression logistic_regression"],
    [/\blin(ear)?[- ]?reg(ression)?\b|\bridge\b|\bols\b/g, "linear regression linear_regression"],
    [/\bdecision trees?\b|\bcart\b/g, "decision tree decision_tree"],
    [/\bauc\b|\broc\b/g, "roc auc roc_auc"],
    [/tic[- ]?tac[- ]?toe|noughts and crosses/g, "tic tac toe tic_tac_toe"],
    [/ping[- ]?pong|table tennis|\bpong\b/g, "pingpong"],
    [/\bheart\b/g, "heart disease heart_disease"],
    [/breast cancer|\bcancer\b|\btumou?rs?\b/g, "breast cancer breast_cancer"],
    [/\bdiabet\w*/g, "diabetes"],
    [/\bhous(e|es|ing)\b|\bhomes?\b|real estate/g, "house prices house_prices"],
    [/\bbikes?\b|\bbicycles?\b|\bcycl\w*/g, "bike share bike_share"],
    [/\bemails?\b|\bjunk\b/g, "spam"],
    [/\bapple\b/g, "aapl"], [/\bmicrosoft\b/g, "msft"], [/\bjp ?morgan\b/g, "jpm"],
    [/\beuro\b|eur\/usd/g, "eurusd"], [/\bpound\b|\bsterling\b|gbp\/usd/g, "gbpusd"], [/\byen\b|usd\/jpy/g, "usdjpy"],
    [/\bstocks?\b|\bshares\b|\bequit\w*|\bforex\b|\bcurrenc\w*|\btrading\b/g, "markets"],
    [/short[- ]term|next[- ]day|daily/g, "markets next day markets_short"],
    [/long[- ]term|\b(3|6|12)[- ]months?\b|\byearly\b/g, "markets months markets_long"],
    [/\bmedic\w*|\bpatients?\b|\bclinical\b|\bhealth\b/g, "medical"],
    [/\bhyper[- ]?param\w*/g, "hyperparameters tuning"],
    [/\boverfit\w*/g, "overfitting"],
    [/\bleak\w*/g, "leakage"],
    [/\bcross[- ]?valid\w*/g, "cross validation"],
    [/\bwalk[- ]?forward\b/g, "walk forward"],
    [/\bsignifican\w*/g, "significant significance"],
  ];
  // Ways of asking that are expanded in QUESTIONS only. (Applied to card text
  // they would mislead: "last week" on a card is not a question about the
  // worst model.)
  const QUESTION_WORDS = [
    [/\bwinn(er|ing)\b|\bwon\b|\bwins?\b|\btop\b|\bstrongest\b/g, "best"],
    [/\bnumber one\b|\bgreatest\b|\bmost accurate\b|\bbest performing\b|\bthe winner\b|\bfirst place\b/g, "best"],
    [/\bworst\b|\bweakest\b|\bcame last\b|\bbottom\b|\blast place\b|\bloser\b|\bleast accurate\b/g, "ranking rank"],
    // Plain-English ways of asking "did it work?" (the same families as MEANINGS in src/llm/english.py)
    [/\bdid (it|they) (work|do well)\b|\bany good\b|\ba success\b|\bhow well\b|\bbetter than guessing\b/g, "beat baseline"],
    [/\bhow come\b|\bfor what reason\b/g, "why reason"],
    [/\bbeats?\b|\boutperform\w*|\bbetter than\b|\bhelp(ed|s)?\b/g, "beat baseline"],
    [/\bcompar\w*|\bvs\.?\b|\bversus\b/g, "versus compare"],
    [/\bp[- ]?values?\b/g, "significant"],
    [/\byou\b|\byour\b|\byourself\b/g, "rongpt"],
    // "can't" would otherwise vanish: it splits into "can" and "t", both ignored words
    [/\bcan'?t\b|\bcannot\b|\bunable\b|\blimit\w*/g, "cannot limitations"],
    // Everyday words for the study's own terms.
    [/\balgorithms?\b|\btechniques?\b|\bapproach(es)?\b|\bclassifiers?\b/g, "method"],
    [/\baccura\w*|\bperform\w*|\bresults?\b|\boutcomes?\b|\bnumbers?\b/g, "score result"],
    [/\bdifference between\b|\bwhich is better\b/g, "versus compare"],
    [/\btest(ed|ing)?\b|\bevaluat\w*|\bmeasur\w*|\bjudg\w*/g, "test evaluation"],
    [/\bfair(ly|ness)?\b|\bsame budget\b|\bequal\w*/g, "fair tuning budget"],
    [/\bexperiments?\b|\bstudy\b|\bproject\b|\bresearch\b/g, "experiment study"],
    [/\bconduct\w*|\bcarried out\b|\bset ?up\b|\bprocedure\b|\bprocess\b|\bsteps?\b|\bprotocol\b/g, "protocol setup"],
    [/\bguess(ing|es)?\b|\bdumb\b|\bcoin flip\b/g, "baseline"],
    [/\bseeds?\b|\brepeat\w*|\bshuffl\w*/g, "seed"],
    [/\b(a|one|single|the) trees?\b/g, " decision tree decision_tree "],
    [/\b(the )?forest\b(?! fire)/g, " random forest random_forest "],
  ];

  /** Question or card text -> list of plain words.
      keepCommon = true keeps words like "who" and "you" (used when a question
      consists of nothing else, e.g. "who are you?"). */
  function words(text, keepCommon = false, isQuestion = false) {
    let t = " " + String(text).toLowerCase().replace(/=x\b/g, "").replace(/(\d),(?=\d)/g, "$1") + " ";   // 4,000 -> 4000
    for (const [pattern, add] of SYNONYMS) {
      pattern.lastIndex = 0;                      // these patterns are reused, so always start at the beginning
      if (pattern.test(t)) t += " " + add;
    }
    // Ways of asking REPLACE the words they match: "which technique won" becomes "which method best".
    // Kept, "technique" and "won" (on no card) would make the question look off-topic.
    if (isQuestion) for (const [pattern, add] of QUESTION_WORDS) t = t.replace(pattern, " " + add + " ");
    return t.replace(/[^a-z0-9_.]+/g, " ").split(" ")
      .map((w) => w.replace(/^\.+|\.+$/g, ""))
      .filter((w) => w && (keepCommon || !STOP.has(w)))
      .map((w) => (w.length > 4 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w));  // plural -> singular
  }

  // ---- index every card once: for each word, how strongly the card "has" it
  const cards = K.cards.map((card) => {
    const weight = new Map();
    const put = (text, w) => { for (const x of words(text)) weight.set(x, Math.max(weight.get(x) || 0, w)); };
    put(card.text, 1); put(card.title, 2); put(card.keywords.join(" "), 3);
    // Cards about RonGPT itself are found through everyday words ("who are you"),
    // so for them the common words are indexed too.
    if (card.kind === "rongpt") for (const x of words(card.keywords.join(" "), true)) weight.set(x, 3);
    return { card, weight };
  });
  // Rare words are more telling than common ones ("inverse document frequency").
  const seenIn = new Map();
  for (const c of cards) for (const w of c.weight.keys()) seenIn.set(w, (seenIn.get(w) || 0) + 1);
  // A word that appears on no card at all is treated as the rarest possible:
  // a question full of such words is about something RonGPT does not know.
  const rarity = (w) => Math.log(1 + cards.length / (seenIn.get(w) || 1));

  // ---- the names a question can mention
  const datasetNames = K.names.datasets.map((n) => ({ id: n, words: words(n.replace(/_/g, " ")) }));
  const modelNames = Object.entries(K.names.models).map(([id, title]) => ({ id, words: words(title) }));
  const domainNames = Object.keys(K.names.domains).map((id) => ({ id, words: [id] }));
  const mentions = (qset, list) => list.filter((n) => n.words.every((w) => qset.has(w)));

  // ---- typos: a word that is on no card is replaced by the closest word that is,
  // if one is close enough ("forrest" -> "forest", "nieghbours" -> "neighbour").
  // Short words are left alone: too many real words are one letter apart.
  const vocab = [...seenIn.keys()].filter((w) => w.length >= 4 && !/\d/.test(w));
  function distance(a, b, max) {            // Damerau-Levenshtein: a swap of two neighbours counts as one
    if (Math.abs(a.length - b.length) > max) return max + 1;
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      for (let j = 1; j <= b.length; j++) {
        const cost = a[i - 1] === b[j - 1] ? 0 : 1;
        d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost);
        if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
      }
    }
    return d[a.length][b.length];
  }
  const fixed = new Map();
  function fix(w) {
    if (seenIn.has(w) || w.length < 5 || /\d/.test(w)) return w;
    if (fixed.has(w)) return fixed.get(w);
    let out = w;
    for (const end of ["ing", "ed", "ly", "es", "er"]) {          // "trained" -> "train"
      if (w.endsWith(end) && seenIn.has(w.slice(0, -end.length))) { out = w.slice(0, -end.length); break; }
    }
    if (out === w) {
      const max = w.length >= 8 ? 2 : 1;
      let best = null, bestD = max + 1;
      for (const v of vocab) {
        if (v[0] !== w[0]) continue;                               // the first letter is rarely the typo
        const dd = distance(w, v, max);
        if (dd < bestD || (dd === bestD && seenIn.get(v) > seenIn.get(best))) { best = v; bestD = dd; }
      }
      if (best && bestD <= max) out = best;
    }
    fixed.set(w, out);
    return out;
  }

  /** The main function: question -> {answer, cards, related, known}. */
  function ask(question) {
    // Correct typos first, so names spelled wrong ("random forrest") are still recognised.
    question = String(question).replace(/[A-Za-z]+/g, (w) => (STOP.has(w.toLowerCase()) ? w : fix(w.toLowerCase())));
    let q = [...new Set(words(question, false, true).map(fix))];
    if (!q.length) q = [...new Set(words(question, true, true))];      // e.g. "who are you?"
    const qset = new Set(q);
    if (!q.length) return { known: false, answer: "Ask me something about the experiment.", cards: [], related: [] };
    const datasets = mentions(qset, datasetNames), models = mentions(qset, modelNames);
    const domains = datasets.length ? [] : mentions(qset, domainNames);
    const wantsWhy = /\bwhy\b|\breason\b|\bhow come\b/.test(question.toLowerCase());
    const wantsOutcome = qset.has("best") || qset.has("beat") || qset.has("significant");
    // What KIND of fact is wanted? Each kind of card answers one kind of question.
    const lower = question.toLowerCase();
    const wants = {
      "params-": /setting|chose|chosen|pick|select|which k\b|parameters? (were|was|did)|best param/.test(lower),
      "time-": /how long|seconds|\btime\b|slow|fast|\btook\b|\btake\b|duration/.test(lower),
      "size-": /\brows?\b|how big|\bsize\b|samples|examples|how much data/.test(lower),
    };
    const wantsHowTo = /how (do|can|to|would)\b|\bcommand|\bwhere\b|which file|\bfolder\b|\binstall/.test(lower);
    const wantsDefinition = /what (is|are|does)|explain|define|meaning|how does|how do /.test(question.toLowerCase());

    const scored = cards.map(({ card, weight }) => {
      let score = 0;
      for (const w of q) if (weight.has(w)) score += rarity(w) * weight.get(w);
      // A card about another dataset or method than the one asked about is the wrong card.
      const has = (name) => name.words.every((w) => weight.has(w));
      for (const d of datasets) score *= has(d) ? 1.6 : 0.3;
      for (const m of models) score *= has(m) ? 1.4 : 0.45;
      for (const d of domains) if (card.id === `domain-${d.id}`) score *= 2.5;
      // Gentle nudges from the kind of question.
      if (models.length >= 2 && card.kind === "pair") score *= 1.5;
      // "How were the models compared?" names no method: it asks how comparing worked, not about one pair.
      if (models.length < 2 && /compar/.test(lower)) score *= card.id === "setup-comparison" ? 3 : card.kind === "pair" ? 0.4 : 1;
      // "Did any model beat guessing?" names nothing: the overall verdict answers it, not one dataset.
      if (wantsOutcome && !datasets.length && !models.length && !domains.length) score *= card.kind === "overall" ? 1.6 : card.kind === "result" ? 0.6 : 1;
      if (models.length === 1 && datasets.length === 1 && card.kind === "score") score *= 1.5;
      if (wantsWhy && (card.kind === "decision" || card.kind === "concept")) score *= 1.7;
      if (wantsOutcome && !wantsWhy && ["result", "domain", "overall", "pair"].includes(card.kind)) score *= 1.5;
      // "Which was the strongest on heart disease?" asks for a result, not for a description of the data.
      if (wantsOutcome && !wantsWhy && card.kind === "dataset") score *= 0.5;
      if (qset.has("rule") && card.kind === "rule") score *= 2;
      // Cards about the runs themselves (settings chosen, time taken, rows used)
      // answer only the matching kind of question.
      // ("Why 4,000 rows?" asks for a reason, not for the row count.)
      for (const [prefix, wanted] of Object.entries(wants)) if (card.id.startsWith(prefix)) score *= wanted && !wantsWhy ? 2.5 : 0.35;
      if (card.kind === "howto") score *= wantsHowTo ? 1.6 : 0.4;
      if (wantsDefinition && (card.kind === "concept" || card.kind === "method")) score *= 1.3;
      if (!datasets.length && !models.length && (card.kind === "score")) score *= 0.5;   // too specific for a general question
      return { card, score };
    }).sort((a, b) => b.score - a.score);

    // "How did KNN and SVM do on spam?" names one dataset and several methods:
    // answer with one score card per method, joined.
    if (datasets.length === 1 && models.length >= 2) {
      const want = models.map((m) => cards.find((c) => c.card.id === `score-${datasets[0].id}-${m.id}`)).filter(Boolean).map((c) => c.card);
      if (want.length >= 2) return { known: true, answer: want.map((c) => c.text).join(" "), cards: want, related: [], coverage: 1 };
    }
    const best = scored[0];
    // How much of the question did the best card actually cover?
    // "coverage" = how much of the question's (rarity-weighted) wording the best
    // card accounts for, before the name adjustments above.
    // A word found only in a card's running text is weak evidence (it counts
    // half): "capital" appears in "Capital Bikeshare", which does not make a
    // question about capital cities a question about bikes.
    const bestWeights = cards.find((c) => c.card === best.card).weight;
    const matched = q.reduce((s, w) => s + rarity(w) * (!bestWeights.has(w) ? 0 : bestWeights.get(w) >= 2 ? 1 : 0.5), 0);
    const coverage = matched / q.reduce((s, w) => s + rarity(w), 0);
    const related = scored.slice(1, 5).filter((s) => s.score > best.score * 0.35).map((s) => s.card);
    if (best.score <= 0 || coverage < 0.45) {
      return { known: false, cards: [], related: scored.slice(0, 3).filter((s) => s.score > 0).map((s) => s.card),
        answer: "I don't have that in my records. I only know this experiment: its datasets, methods, settings, results, " +
                "statistical tests and the decisions behind them." };
    }
    const chosen = [best.card];
    return { known: true, answer: chosen.map((c) => c.text).join(" "), cards: chosen, related, coverage };
  }

  return { ask, words, size: cards.length };
}

// ====================================================================== writer
/* The language model that turns the card into an answer (src/llm/chat.py).
   It reads  <bos> your question <card> the card <sep>  and writes the answer
   one word piece at a time, each one drawn at random from its most likely
   next pieces: that is why every answer is different. Then the same
   fact-check as in Python; after 3 failed attempts the card itself is shown. */
function createWriter(C, GPT) {
  const SPECIALS = ["<pad>", "<bos>", "<card>", "<none>", "<sep>", "<eos>", "<unk>"];
  const [, BOS, CARD, NONE, SEP, EOS, UNK] = SPECIALS.map((_, i) => i);
  const g = new GPT(C);
  const PIECE = /(\s*)(\d|[A-Za-z_]+(?:['\-][A-Za-z_]+)*|[^\sA-Za-z0-9])/gu;
  const NUMBER = /\d+(?:[.,]\d+)*/g;
  const pieces = (text) => [...String(text).matchAll(PIECE)].map((m) => (m[1] ? "▁" : "") + m[2]);
  const join = (toks) => toks.join("").split("▁").join(" ").trim();
  const encode = (text) => pieces(text).map((t) => (t in g.id ? g.id[t] : UNK));
  const sentences = (text) => String(text).split(/\s+/).join(" ").split(/(?<=[.!?])\s+(?=[A-Z("])/).filter(Boolean);

  // The card as the model reads it: whole sentences, up to max_card_tokens.
  function cardText(text) {
    const out = []; let n = 0;
    for (const s of sentences(text)) {
      const k = pieces(" " + s).length;
      if (out.length && n + k > C.max_card_tokens) break;
      out.push(s); n += k;
    }
    let t = out.join(" ");
    if (n > C.max_card_tokens) t = join(pieces(t).slice(0, C.max_card_tokens));
    return t;
  }
  function prompt(question, card) {
    const q = encode(question.toLowerCase().trim()).slice(0, C.max_question);
    return [BOS, ...q, CARD, ...(card ? encode(card) : [NONE]), SEP];
  }

  // The same five rules as fact_check() in src/llm/chat.py.
  // bare(): pieces without the space marker, harmless rewordings undone ("doesn't" -> "does not").
  function bare(text) {
    let t = " " + text + " ";
    for (const [a, b] of C.reword || []) t = t.split(b).join(a);
    return pieces(t).map((x) => x.replace(/^▁/, ""));
  }
  const grams = (toks, n = 3) => { const g = new Set(); for (let i = 0; i + n <= toks.length; i++) g.add(toks.slice(i, i + n).join("")); return g; };
  const ownGrams = new Set((C.phrases || []).flatMap((p) => [...grams(bare(p))]));
  function factCheck(answer, card, unk) {
    const problems = answer.trim() ? [] : ["empty answer"], norm = (n) => n.replace(/,/g, "");
    if (unk) problems.push("contains an unknown word");
    const allowed = new Set((String(card || "").match(NUMBER) || []).map(norm));
    const wrong = (answer.match(NUMBER) || []).filter((n) => !allowed.has(norm(n)));
    if (wrong.length) problems.push("numbers not on the card: " + wrong.join(", "));
    const la = answer.toLowerCase(), lc = String(card || "").toLowerCase();
    const extra = C.names.filter((n) => la.includes(n) && !lc.includes(n));
    if (extra.length) problems.push("names not on the card: " + extra.join(", "));
    const a = bare(answer);
    if (card) {
      const c = bare(card), need = Math.min(8, c.length, ...sentences(card).map((x) => bare(x).length));
      const g = new Set(); for (let i = 0; i + need <= c.length; i++) g.add(c.slice(i, i + need).join(""));
      let used = false; for (let i = 0; i + need <= a.length && !used; i++) used = g.has(a.slice(i, i + need).join(""));
      if (!used) problems.push("does not use the card");
    }
    if (C.phrases) {
      const known = grams(bare(card || "")), mine = [...grams(a)];
      if (mine.length) {
        const unknown = mine.filter((x) => !known.has(x) && !ownGrams.has(x)).length, cover = 1 - unknown / mine.length;
        const joins = 2 * Math.max(1, sentences(answer).length);   // joining two sentences makes up to 2 phrases of neither
        if (unknown > Math.max(joins, (1 - C.min_coverage) * mine.length)) problems.push(`made-up text: only ${Math.round(cover * 100)}% of its phrases are from the card`);
      }
    }
    return { ok: !problems.length, problems };
  }

  // The pieces that would repeat an n-piece phrase already written (src/llm/chat.py: banned).
  function banned(written, n) {
    if (n <= 0 || written.length < n - 1) return [];
    const tail = written.slice(written.length - n + 1), out = [];
    for (let i = 0; i + n - 1 < written.length; i++) if (tail.every((t, k) => written[i + k] === t)) out.push(written[i + n - 1]);
    return out;
  }

  /* Write one answer. A generator: yields the text so far after every piece,
     so the page can show it being written. */
  function* write(question, card, { temperature = C.sample.temperature, rand = Math.random } = {}) {
    const s = C.sample;
    g.reset();
    let out;
    for (const id of prompt(question, card)) out = g.step(id);
    const ids = [];
    while (ids.length < s.max_new_tokens && g.pos < g.B) {
      const scores = Float64Array.from(out.logits);
      for (const b of banned(ids, s.no_repeat_ngram || 3)) scores[b] = -Infinity;   // no-repeat 3-grams, as in chat.py
      const p = g.distribution(scores, temperature, s.top_k, s.top_p);
      let r = rand(), k = 0;
      while (k < p.length - 1 && (r -= p[k]) >= 0) k++;
      while (p[k] === 0 && k > 0) k--;
      if (k === EOS) break;
      ids.push(k);
      yield { text: join(ids.filter((i) => i >= SPECIALS.length || i === UNK).map((i) => g.tok[i])), done: false };
      out = g.step(k);
    }
    const text = join(ids.filter((i) => i >= SPECIALS.length).map((i) => g.tok[i]));
    yield { text, done: true, check: factCheck(text, card, ids.includes(UNK)) };
  }

  return { write, cardText, prompt, factCheck, pieces, banned, model: g };
}

if (typeof module !== "undefined") module.exports = { createEngine, createWriter };   // for tests in Node

// ======================================================================== page
if (typeof document !== "undefined") (function page() {
  const K = window.KNOWLEDGE, log = document.getElementById("chat"), list = document.getElementById("questions");
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  if (!K) { log.append(el("div", "banner warn", "No knowledge base yet. Run:  python run.py knowledge")); return; }
  const engine = createEngine(K);

  document.getElementById("kb-note").textContent =
    `RonGPT knows ${engine.size} facts about the experiment, built from the statistics of ${K.generated}.` +
    (K.quick ? " These come from a quick smoke test, not the full study." : "");

  const SOURCE = {
    result: "computed result", score: "computed score", overall: "computed statistics", pair: "computed statistics",
    domain: "computed result", setup: "from config.yaml", leakage: "from the leakage report", method: "from the method's file",
    dataset: "from the dataset loader", run: "from the raw result files", howto: "from the README", decision: "from DECISIONS.md", rule: "from the README", concept: "explanation", rongpt: "about RonGPT",
  };

  function addQuestion(text) { log.append(el("div", "msg you", text)); }
  // Some cards come from Markdown lists ("It can: - write ... - handle ... It
  // cannot: - use ..."), which arrive as one line. Turn them back into lists.
  function render(text) {
    const parts = text.split(/ - (?=\S)/);
    if (parts.length < 3) return [el("p", "", text)];
    const out = [el("p", "", parts[0])];
    let list = el("ul");
    out.push(list);
    for (const item of parts.slice(1)) {
      const head = item.match(/^(.*?)\s+([A-Z][^.:]{0,40}:)$/);   // "... per report It cannot:" -> item, then a new heading
      list.append(el("li", "", head ? head[1] : item));
      if (head) { out.push(el("p", "", head[2])); list = el("ul"); out.push(list); }
    }
    return out;
  }
  // ---- the language model (data/rongpt_chat.js); without it, answers are the cards themselves
  const C = window.RONGPT_CHAT;
  const writer = C && window.RonGPT ? createWriter(C, window.RonGPT.GPT) : null;
  let temperature = C ? C.sample.temperature : 0.8, busy = false;

  function sourceLine(result) {
    const verified = result.cards.every((c) => c.verified === true);
    return [...new Set(result.cards.map((c) => SOURCE[c.kind] || c.kind))].join(", ") +
      (verified ? " · every number checked against the statistics" : "");
  }
  function relatedRow(result) {
    const row = el("div", "chips");
    row.append(el("span", "small", result.known ? "Related:" : "Closest things I do know:"));
    for (const c of result.related) {
      const b = el("button", "chip", c.title);
      b.type = "button";
      b.addEventListener("click", () => submit(questionFor[c.id] || c.title, c.id));
      row.append(b);
    }
    return row;
  }
  // The answer as the card says it (no language model available).
  function addAnswer(result) {
    const box = el("div", "msg bot");
    box.append(...render(result.answer));
    if (result.known) box.append(el("p", "src", sourceLine(result)));
    if (result.related.length) box.append(relatedRow(result));
    log.append(box);
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // The language model writes the answer, live. Up to `attempts` tries to pass the fact-check.
  async function writeAnswer(question, result, box) {
    busy = true;
    const card = result.known ? writer.cardText(result.cards.map((c) => c.text).join(" ")) : null;
    const text = el("p", "writing"), meta = el("p", "src");
    box.replaceChildren(text, meta);
    let final = null, attempt = 0;
    while (attempt < C.sample.attempts && !(final && final.check.ok)) {
      attempt++;
      meta.textContent = `RonGPT is writing${attempt > 1 ? ` (attempt ${attempt}: the last one failed the fact-check)` : ""}…`;
      let n = 0;
      for (const step of writer.write(question, card, { temperature })) {
        text.textContent = step.text;
        if (step.done) final = step;
        if (++n % 3 === 0) await new Promise((r) => setTimeout(r, 0));   // let the page draw the new words
      }
    }
    box.classList.remove("pending");
    if (final.check.ok) {
      box.replaceChildren(...render(final.text));
      meta.textContent = `Written by RonGPT, word by word · fact-check passed${attempt > 1 ? ` on attempt ${attempt}` : ""}` +
        (result.known ? " · " + sourceLine(result) : "");
    } else {
      box.replaceChildren(...render(result.answer));
      meta.textContent = `RonGPT's ${attempt} attempts failed the fact-check (${final.check.problems[0]}), so the record itself is shown.`;
    }
    box.append(meta);
    if (result.known) {
      const det = el("details", "card-src");
      det.append(el("summary", "", "What RonGPT read"), el("p", "small", card));
      box.append(det);
    }
    const again = el("button", "chip", "↻ Answer again");
    again.type = "button";
    again.addEventListener("click", () => {
      if (busy) return;
      const b = el("div", "msg bot pending"); log.append(b); writeAnswer(question, result, b);
    });
    const tools = el("div", "chips"); tools.append(again);
    box.append(tools);
    if (result.related.length) box.append(relatedRow(result));
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
    busy = false;
  }

  // Every question on the page is tied to one card (knowledge.js: questions), so no search is needed.
  const cardById = Object.fromEntries(K.cards.map((c) => [c.id, c]));
  const questionFor = {};
  for (const g of K.questions || []) for (const q of g.questions) questionFor[q.card] = questionFor[q.card] || q.q;
  // "Related": other cards of the same kind that also have a question on the page.
  const related = (card) => K.cards.filter((c) => c.id !== card.id && c.kind === card.kind && questionFor[c.id]).slice(0, 3);

  function submit(question, cardId) {
    const card = cardById[cardId];
    if (!card || busy) return;
    addQuestion(question);
    const result = { known: true, answer: card.text, cards: [card], related: related(card) };
    if (!writer) { addAnswer(result); return; }
    const box = el("div", "msg bot pending");
    log.append(box);
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
    writeAnswer(question, result, box);
  }

  // ---- the question list, grouped; the first group starts open
  (K.questions || []).forEach((g, i) => {
    const det = el("details", "qgroup");
    det.open = i === 0;
    det.append(el("summary", "", `${g.group} (${g.questions.length})`));
    const ul = el("ul");
    for (const q of g.questions) {
      const b = el("button", "q", q.q);
      b.type = "button";
      b.addEventListener("click", () => { submit(q.q, q.card); log.scrollIntoView({ behavior: "smooth", block: "start" }); });
      const li = el("li"); li.append(b); ul.append(li);
    }
    det.append(ul);
    list.append(det);
  });

  if (writer) {
    document.getElementById("kb-note").textContent +=
      ` Answers are written by RonGPT's own language model: ${C.n_parameters.toLocaleString("en-US")} weights, trained from scratch` +
      ` on this laptop${C.quick ? " (a --quick test model: run  python run.py chat  for the real one)" : ""}.`;
    const dial = el("label", "small temp"), val = el("b", "", temperature.toFixed(2));
    const r = document.createElement("input");
    Object.assign(r, { type: "range", min: 0.2, max: 1.4, step: 0.05, value: temperature });
    r.addEventListener("input", () => { temperature = +r.value; val.textContent = temperature.toFixed(2); });
    dial.append("Creativity (temperature) ", val, " ", r,
      el("span", "", " low = safe and repetitive, high = more varied and more mistakes (the fact-check catches them)"));
    document.getElementById("dial").append(dial);
    log.append(el("div", "msg bot", "Hi, I'm RonGPT. Pick any question below and I'll answer it from the study's records."));
    // A link ending in #q-<card id> opens with that question asked (handy for sharing one answer).
    const wanted = decodeURIComponent(location.hash.replace(/^#q-/, ""));
    if (location.hash.startsWith("#q-") && questionFor[wanted]) submit(questionFor[wanted], wanted);
  } else {
    log.append(el("div", "banner warn", "RonGPT's language model is not trained yet, so answers are the records themselves. To train it:  python run.py chat"));
    log.append(el("div", "msg bot", "Pick any question below. The answers are the study's own records."));
  }
})();
