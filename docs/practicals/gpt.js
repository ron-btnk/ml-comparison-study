/* RonGPT in the browser: the same transformer as src/llm/model.py, the same
   tokenizer, sampling and fact-check, in plain JavaScript.

   The weights come from docs/data/practical_rongpt.js (exported from
   models/llm_placeholder.pt by `python run.py practicals`).
   tests/test_practicals.js checks that the scores for the next token match
   PyTorch's, and that greedy writing produces the very same tokens.

   One token at a time:
     token + position embedding
     6 x [ layer norm -> self-attention (causal) -> add
           layer norm -> feed-forward (GELU)      -> add ]
     final layer norm -> a score for every token in the vocabulary
   A "key/value cache" keeps each layer's keys and values for the tokens
   already read, so a new token costs one pass, not a pass over everything. */

(function (root) {
  "use strict";
  const decode = (o) => (root.Engine || require("./engine.js")).decode(o);

  // erf for the exact GELU PyTorch uses (Numerical Recipes, relative error < 1.2e-7)
  function erf(x) {
    const z = Math.abs(x), t = 2 / (2 + z);
    const ty = 4 * t - 2;
    const cof = [-1.3026537197817094, 6.4196979235649026e-1, 1.9476473204185836e-2, -9.561514786808631e-3,
      -9.46595344482036e-4, 3.66839497852761e-4, 4.2523324806907e-5, -2.0278578112534e-5, -1.624290004647e-6,
      1.30365583558e-6, 1.5626441722e-8, -8.5238095915e-8, 6.529054439e-9, 5.059343495e-9, -9.91364156e-10,
      -2.27365122e-10, 9.6467911e-11, 2.394038e-12, -6.886027e-12, 8.94487e-13, 3.13092e-13, -1.12708e-13,
      3.81e-16, 7.106e-15, -1.523e-15, -9.4e-17, 1.21e-16, -2.8e-17];
    let d = 0, dd = 0;
    for (let j = cof.length - 1; j > 0; j--) { const tmp = d; d = ty * d - dd + cof[j]; dd = tmp; }
    const erfc = t * Math.exp(-z * z + 0.5 * (cof[0] + ty * d) - dd);
    return x >= 0 ? 1 - erfc : erfc - 1;
  }
  const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

  class GPT {
    constructor(R) {
      this.R = R;
      const c = R.config;
      this.D = c.d_model; this.H = c.n_heads; this.L = c.n_layers; this.V = c.vocab_size; this.B = c.block_size;
      const w = {};
      for (const [k, v] of Object.entries(R.weights)) w[k] = decode(v);
      this.w = w;
      this.tok = R.tokens; this.id = Object.fromEntries(R.tokens.map((t, i) => [t, i]));
    }
    // y = W x + b, W stored (out, in) row by row, as in PyTorch's Linear
    lin(W, b, x, out, nOut, nIn) {
      for (let o = 0; o < nOut; o++) {
        let s = b ? b[o] : 0; const r = o * nIn;
        for (let i = 0; i < nIn; i++) s += W[r + i] * x[i];
        out[o] = s;
      }
      return out;
    }
    norm(x, g, b) {
      const n = x.length; let m = 0, v = 0;
      for (let i = 0; i < n; i++) m += x[i];
      m /= n;
      for (let i = 0; i < n; i++) v += (x[i] - m) ** 2;
      const inv = 1 / Math.sqrt(v / n + 1e-5), out = new Float64Array(n);
      for (let i = 0; i < n; i++) out[i] = (x[i] - m) * inv * g[i] + b[i];
      return out;
    }
    reset() { this.K = Array.from({ length: this.L }, () => []); this.Vc = Array.from({ length: this.L }, () => []); this.pos = 0; }

    // Read one token; return the scores for the next one and the last layer's attention.
    step(id) {
      const { D, H, w } = this, hd = D / H, t = this.pos++;
      let x = new Float64Array(D);
      const te = w["token_embedding.weight"], pe = w["position_embedding.weight"];
      for (let i = 0; i < D; i++) x[i] = te[id * D + i] + pe[t * D + i];
      const qkv = new Float64Array(3 * D), att = new Float64Array(D), proj = new Float64Array(D);
      const h1 = new Float64Array(4 * D), h2 = new Float64Array(D);
      let lastAttention = null;
      for (let l = 0; l < this.L; l++) {
        const p = `blocks.${l}.`;
        const a = this.norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"]);
        this.lin(w[p + "attention.qkv.weight"], w[p + "attention.qkv.bias"], a, qkv, 3 * D, D);
        const q = qkv.slice(0, D), k = qkv.slice(D, 2 * D), v = qkv.slice(2 * D);
        this.K[l].push(k); this.Vc[l].push(v);
        const n = this.K[l].length, avg = new Float64Array(n);
        for (let hh = 0; hh < H; hh++) {
          const o = hh * hd, sc = new Float64Array(n);
          let mx = -Infinity;
          for (let s = 0; s < n; s++) {
            let dot = 0; const ks = this.K[l][s];
            for (let i = 0; i < hd; i++) dot += q[o + i] * ks[o + i];
            sc[s] = dot / Math.sqrt(hd); if (sc[s] > mx) mx = sc[s];
          }
          let sum = 0;
          for (let s = 0; s < n; s++) { sc[s] = Math.exp(sc[s] - mx); sum += sc[s]; }
          for (let i = 0; i < hd; i++) att[o + i] = 0;
          for (let s = 0; s < n; s++) {
            const wgt = sc[s] / sum, vs = this.Vc[l][s];
            avg[s] += wgt / H;
            for (let i = 0; i < hd; i++) att[o + i] += wgt * vs[o + i];
          }
        }
        if (l === this.L - 1) lastAttention = avg;
        this.lin(w[p + "attention.proj.weight"], w[p + "attention.proj.bias"], att, proj, D, D);
        for (let i = 0; i < D; i++) x[i] += proj[i];
        const b = this.norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"]);
        this.lin(w[p + "feed_forward.0.weight"], w[p + "feed_forward.0.bias"], b, h1, 4 * D, D);
        for (let i = 0; i < 4 * D; i++) h1[i] = gelu(h1[i]);
        this.lin(w[p + "feed_forward.2.weight"], w[p + "feed_forward.2.bias"], h1, h2, D, 4 * D);
        for (let i = 0; i < D; i++) x[i] += h2[i];
      }
      const f = this.norm(x, w["final_norm.weight"], w["final_norm.bias"]);
      const logits = this.lin(te, null, f, new Float64Array(this.V), this.V, D);   // weight tying: the embedding table
      return { logits, attention: lastAttention };
    }

    // ------------------------------------------------------------ tokenizer
    promptTokens(b) {
      return ["<bos>", "domain", "=", ...b.domain.split(" "), ";", "best", "=", ...b.best_model.split(" "),
        ";", "best_score", "=", "<best_score>", ";", "baseline", "=", ...b.baseline.split(" "),
        ";", "base_score", "=", "<base_score>", ";", "verdict", "=", b.verdict, "<sep>"];
    }
    unknownWords(b) { return this.promptTokens(b).filter((t) => !(t in this.id)); }
    toWords(ids, b) {
      const out = [];
      let digits = "";
      for (const i of ids) {
        const t = this.tok[i];
        if (t.length === 2 && t[0] === "#") { digits += t[1]; continue; }
        if (digits) { out.push(digits); digits = ""; }
        if (["<pad>", "<bos>", "<sep>", "<eos>"].includes(t)) continue;
        out.push(t === "<best_score>" ? b.best_score : t === "<base_score>" ? b.baseline_score : t);
      }
      if (digits) out.push(digits);
      return out;
    }

    // ------------------------------------------------------------ sampling (src/llm/sample.py)
    distribution(logits, temperature, topK, topP) {
      const z = Array.from(logits, (v) => v / Math.max(temperature, 1e-6));
      if (topK && topK < z.length) {
        const cutoff = [...z].sort((a, b) => b - a)[topK - 1];
        for (let i = 0; i < z.length; i++) if (z[i] < cutoff) z[i] = -Infinity;
      }
      const mx = Math.max(...z); let s = 0;
      const p = z.map((v) => { const e = Math.exp(v - mx); s += e; return e; }).map((v) => v / s);
      if (topP && topP < 1) {
        const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
        let cum = 0; const keep = new Array(p.length).fill(0); let tot = 0;
        for (const [v, i] of order) { if (cum < topP) { keep[i] = v; tot += v; } cum += v; }
        return keep.map((v) => v / tot);
      }
      return p;
    }

    // Write a report. Calls onToken after every token (for the live view);
    // `rand` is a function returning numbers in [0, 1).
    *write(block, { temperature = 0.8, topK = 40, topP = 0.95, maxNew = 120, rand = Math.random, greedy = false } = {}) {
      this.reset();
      const prompt = this.promptTokens(block).map((t) => this.id[t]);
      let out;
      for (const id of prompt) out = this.step(id);
      const ids = [];
      for (let n = 0; n < maxNew && this.pos < this.B; n++) {
        const probs = greedy ? null : this.distribution(out.logits, temperature, topK, topP);
        let chosen;
        if (greedy) chosen = out.logits.indexOf(Math.max(...out.logits));
        else { let r = rand(); chosen = 0; while (chosen < probs.length - 1 && (r -= probs[chosen]) >= 0) chosen++; while (probs[chosen] === 0 && chosen > 0) chosen--; }
        const top = (probs || Array.from(out.logits)).map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 8)
          .filter(([p]) => greedy || p > 0).map(([p, i]) => ({ token: this.tok[i], p: greedy ? null : p }));
        const attention = Array.from(out.attention);   // over every token so far: the input, then its own words
        yield { chosen: this.tok[chosen], id: chosen, top, attention, done: chosen === this.id["<eos>"] };
        if (chosen === this.id["<eos>"]) return;
        ids.push(chosen);
        out = this.step(chosen);
      }
    }
  }

  // ---------------------------------------------------------------- text and fact-check
  function detokenize(words) {
    let text = words.join(" ");
    for (const mark of [",", ".", ":", ";", ")"]) text = text.split(` ${mark} `).join(`${mark} `);
    text = text.replace(/ ([,.:;)])$/, "$1").split("( ").join("(");
    return text.replace(/(^|\. )([a-z])/g, (_, a, b) => a + b.toUpperCase());
  }
  function normalise(n) {
    n = n.replace(/,/g, "");
    if (n.includes(".")) n = n.replace(/0+$/, "").replace(/\.$/, "");
    return n === "-0" || n === "" ? "0" : n;
  }
  function contains(words, phrase) {
    const t = phrase.split(" "), n = t.length;
    for (let i = 0; i + n <= words.length; i++) if (t.every((w, j) => words[i + j] === w)) return true;
    return false;
  }
  // src/llm/check.py, returning every check separately so the page can show each one.
  function factCheck(words, block, lists) {
    const NUMBER = new RegExp(lists.number, "g"), text = words.join(" ");
    const found = (text.match(NUMBER) || []).map(normalise);
    const allowed = new Set([normalise(block.best_score), normalise(block.baseline_score)]);
    const wrong = found.filter((n) => !allowed.has(n));
    const namesBase = (b) => lists.baseline_nouns.some((noun) => contains(words, `${b} ${noun}`));
    const others = lists.models.filter((m) => m !== block.best_model && contains(words, m))
      .concat(lists.baselines.filter((b) => b !== block.baseline && namesBase(b)));
    const right = lists.significance[block.verdict].some((p) => contains(words, p));
    const wrongV = Object.entries(lists.significance).filter(([v, ps]) => v !== block.verdict && ps.some((p) => contains(words, p))).map(([v]) => v);
    const checks = [
      { name: "Only the input's numbers", ok: !wrong.length, detail: wrong.length ? `not in the input: ${wrong.join(", ")}` : `numbers used: ${found.join(", ") || "none"}` },
      { name: "Best model's score is stated", ok: found.includes(normalise(block.best_score)), detail: block.best_score },
      { name: "Right model named", ok: contains(words, block.best_model), detail: block.best_model },
      { name: "Right baseline named", ok: namesBase(block.baseline), detail: block.baseline },
      { name: "No other model or baseline named", ok: !others.length, detail: others.length ? others.join(", ") : "none" },
      { name: "States the correct verdict", ok: right, detail: block.verdict.replace(/_/g, " ") },
      { name: "No contradicting verdict", ok: !wrongV.length, detail: wrongV.length ? wrongV.join(", ") : "none" },
    ];
    return { ok: checks.every((c) => c.ok), checks };
  }

  const api = { GPT, detokenize, factCheck, normalise };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RonGPT = api;
})(typeof window !== "undefined" ? window : globalThis);
