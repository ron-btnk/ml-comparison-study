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
    "much many more most very just also s t use used using there their them").split(" "));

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
    [/\bworst\b|\bweakest\b|\bcame last\b|\bbottom\b/g, "ranking rank"],
    [/\bbeats?\b|\boutperform\w*|\bbetter than\b|\bhelp(ed|s)?\b/g, "beat baseline"],
    [/\bcompar\w*|\bvs\.?\b|\bversus\b/g, "versus compare"],
    [/\bp[- ]?values?\b/g, "significant"],
    [/\byou\b|\byour\b|\byourself\b/g, "rongpt"],
  ];

  /** Question or card text -> list of plain words.
      keepCommon = true keeps words like "who" and "you" (used when a question
      consists of nothing else, e.g. "who are you?"). */
  function words(text, keepCommon = false, isQuestion = false) {
    let t = " " + String(text).toLowerCase().replace(/=x\b/g, "").replace(/(\d),(?=\d)/g, "$1") + " ";   // 4,000 -> 4000
    for (const [pattern, add] of isQuestion ? [...SYNONYMS, ...QUESTION_WORDS] : SYNONYMS) {
      pattern.lastIndex = 0;                      // these patterns are reused, so always start at the beginning
      if (pattern.test(t)) t += " " + add;
    }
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

  /** The main function: question -> {answer, cards, related, known}. */
  function ask(question) {
    let q = [...new Set(words(question, false, true))];
    if (!q.length) q = [...new Set(words(question, true, true))];      // e.g. "who are you?"
    const qset = new Set(q);
    if (!q.length) return { known: false, answer: "Ask me something about the experiment.", cards: [], related: [] };
    const datasets = mentions(qset, datasetNames), models = mentions(qset, modelNames);
    const domains = datasets.length ? [] : mentions(qset, domainNames);
    const wantsWhy = /\bwhy\b|\breason\b/.test(question.toLowerCase());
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
      if (models.length === 1 && datasets.length === 1 && card.kind === "score") score *= 1.5;
      if (wantsWhy && (card.kind === "decision" || card.kind === "concept")) score *= 1.7;
      if (wantsOutcome && !wantsWhy && ["result", "domain", "overall", "pair"].includes(card.kind)) score *= 1.5;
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

if (typeof module !== "undefined") module.exports = { createEngine };   // for tests in Node

// ======================================================================== page
if (typeof document !== "undefined") (function page() {
  const K = window.KNOWLEDGE, log = document.getElementById("chat"), form = document.getElementById("ask");
  const input = document.getElementById("q"), chips = document.getElementById("suggest");
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  if (!K) { log.append(el("div", "banner warn", "No knowledge base yet. Run:  python run.py knowledge")); return; }
  const engine = createEngine(K);

  document.getElementById("kb-note").textContent =
    `RonGPT knows ${engine.size} facts about the experiment, built from the statistics of ${K.generated}.` +
    (K.quick ? " These come from a quick smoke test, not the full study." : "");

  const SOURCE = {
    result: "computed result", score: "computed score", overall: "computed statistics", pair: "computed statistics",
    domain: "computed result", setup: "from config.yaml", leakage: "from the leakage report", method: "from the method's file",
    dataset: "from the dataset loader", llm: "from docs/LLM.md", run: "from the raw result files", howto: "from the README", decision: "from DECISIONS.md", rule: "from the README", concept: "explanation", rongpt: "about RonGPT",
  };

  function addQuestion(text) { log.append(el("div", "msg you", text)); }
  function addAnswer(result) {
    const box = el("div", "msg bot");
    box.append(el("p", "", result.answer));
    if (result.known) {
      const meta = el("p", "src");
      const verified = result.cards.every((c) => c.verified === true);
      meta.textContent = [...new Set(result.cards.map((c) => SOURCE[c.kind] || c.kind))].join(", ") +
        (verified ? " · every number checked against the statistics" : "");
      box.append(meta);
    }
    if (result.related.length) {
      const row = el("div", "chips");
      row.append(el("span", "small", result.known ? "Related:" : "Closest things I do know:"));
      for (const c of result.related) {
        const b = el("button", "chip", c.title);
        b.type = "button";
        b.addEventListener("click", () => { addQuestion(c.title); addAnswer({ known: true, answer: c.text, cards: [c], related: [] }); });
        row.append(b);
      }
      box.append(row);
    }
    log.append(box);
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  function submit(text) {
    const question = text.trim();
    if (!question) return;
    addQuestion(question);
    addAnswer(engine.ask(question));
    input.value = "";
  }

  form.addEventListener("submit", (e) => { e.preventDefault(); submit(input.value); });
  const firstDataset = K.names.datasets[0].replace(/_/g, " ");
  for (const s of ["Which method was best overall?", `Which model won on ${firstDataset}?`, "Did anything beat the baselines in markets?",
    "How does a random forest work?", "Is gradient boosting better than a decision tree?", "What is walk-forward?",
    "How many seeds were used?", "How did you check for data leakage?", "Why was the tuning metric changed?", "Who are you?"]) {
    const b = el("button", "chip", s);
    b.type = "button";
    b.addEventListener("click", () => submit(s));
    chips.append(b);
  }
  addAnswer(engine.ask("who are you"));
})();
