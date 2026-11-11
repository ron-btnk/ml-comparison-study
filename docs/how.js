/* Drawings and the interactive demo for how-it-works.html.

   Three parts:
     1. the cross-validation and walk-forward diagrams (drawn from numbers, so
        they are easy to change)
     2. a working k-nearest-neighbours demo on a <canvas>
     3. the language-model section, shown only if data/llm-trace.js exists
*/
"use strict";

const SVG = "http://www.w3.org/2000/svg";
function rect(parent, cls, x, y, w, hgt) {
  const r = document.createElementNS(SVG, "rect");
  r.setAttribute("class", cls);
  for (const [k, v] of Object.entries({ x, y, width: w, height: hgt, rx: 3 })) r.setAttribute(k, v);
  parent.append(r);
}

// ---------------------------------------------------------------- 1. diagrams
// Five-fold cross-validation: the train part (x 150..790) cut into 5 equal
// pieces; in fold i, piece i is the check piece.
(function drawFolds() {
  const g = document.getElementById("folds"), x0 = 150, total = 640, piece = total / 5;
  for (let fold = 0; fold < 5; fold++) {
    for (let p = 0; p < 5; p++) {
      rect(g, p === fold ? "test" : "train", x0 + p * piece + 1, 70 + fold * 26, piece - 2, 18);
    }
  }
})();

// Walk-forward: training always starts at the beginning and grows; then a gap;
// then the test block. Same arithmetic as mlstudy/splits.py: walk_forward().
(function drawWalkForward() {
  const g = document.getElementById("wf"), x0 = 150, total = 820, folds = 5, minTrain = 0.5, gap = 14;
  const firstTest = total * minTrain, block = (total - firstTest) / folds;
  for (let k = 0; k < folds; k++) {
    const y = 10 + k * 30, start = firstTest + k * block;
    const label = document.createElementNS(SVG, "text");
    label.setAttribute("x", 10); label.setAttribute("y", y + 15); label.textContent = `Fold ${k + 1}`;
    g.append(label);
    rect(g, "unused", x0, y, total, 20);
    rect(g, "train", x0, y, start - gap, 20);
    rect(g, "gap", x0 + start - gap, y, gap, 20);
    rect(g, "test", x0 + start, y, block, 20);
  }
})();

// --------------------------------------------------------------- 2. KNN demo
(function knnDemo() {
  const canvas = document.getElementById("knn"), ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const slider = document.getElementById("k"), kLabel = document.getElementById("kval"), vote = document.getElementById("vote");
  const BLUE = "#2a78d6", ORANGE = "#eb6834", BLUE_T = "rgba(42,120,214,0.20)", ORANGE_T = "rgba(235,104,52,0.20)";

  // A fixed "random" generator, so everyone sees the same points.
  let seed = 7;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const noise = () => (rand() + rand() + rand() - 1.5) * 0.22;

  // Two interleaved half-circles, the same shape as the pictures on the Methods tab.
  const points = [];
  for (let i = 0; i < 70; i++) {
    const a = Math.PI * rand();
    points.push({ x: Math.cos(a) + noise(), y: Math.sin(a) + noise(), c: 0 });
    points.push({ x: 1 - Math.cos(a) + noise(), y: 0.45 - Math.sin(a) + noise(), c: 1 });
  }
  // data coordinates -> pixels
  const px = (x) => ((x + 1.6) / 4.2) * W, py = (y) => H - ((y + 1.2) / 2.9) * H;
  const dx = (p) => (p / W) * 4.2 - 1.6, dy = (p) => ((H - p) / H) * 2.9 - 1.2;

  /** The k training points closest to (x, y). This IS the whole algorithm. */
  function neighbours(x, y, k) {
    return points
      .map((p) => ({ p, d: (p.x - x) ** 2 + (p.y - y) ** 2 }))
      .sort((a, b) => a.d - b.d)
      .slice(0, k);
  }
  const predict = (x, y, k) => {
    const votes = neighbours(x, y, k).reduce((s, n) => s + n.p.c, 0);
    return { cls: votes * 2 > k ? 1 : 0, votes };
  };

  let background = null;
  function drawBackground(k) {
    const step = 10;
    ctx.clearRect(0, 0, W, H);
    for (let gx = 0; gx < W; gx += step) {
      for (let gy = 0; gy < H; gy += step) {
        ctx.fillStyle = predict(dx(gx + step / 2), dy(gy + step / 2), k).cls ? ORANGE_T : BLUE_T;
        ctx.fillRect(gx, gy, step, step);
      }
    }
    for (const p of points) {
      ctx.beginPath(); ctx.arc(px(p.x), py(p.y), 5, 0, 2 * Math.PI);
      ctx.fillStyle = p.c ? ORANGE : BLUE; ctx.fill();
    }
    background = ctx.getImageData(0, 0, W, H);
  }

  function probe(evt) {
    const r = canvas.getBoundingClientRect();
    const mx = ((evt.clientX - r.left) / r.width) * W, my = ((evt.clientY - r.top) / r.height) * H;
    const k = +slider.value, x = dx(mx), y = dy(my);
    ctx.putImageData(background, 0, 0);
    const near = neighbours(x, y, k);
    ctx.lineWidth = 1.2; ctx.strokeStyle = "rgba(120,120,115,0.9)";
    for (const n of near) { ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(px(n.p.x), py(n.p.y)); ctx.stroke(); }
    const { cls, votes } = predict(x, y, k);
    ctx.beginPath(); ctx.arc(mx, my, 8, 0, 2 * Math.PI);
    ctx.fillStyle = cls ? ORANGE : BLUE; ctx.fill();
    ctx.lineWidth = 2.5; ctx.strokeStyle = "#fcfcfb"; ctx.stroke();
    vote.textContent = `The ${k} nearest points vote: ${k - votes} blue, ${votes} orange → predicted ${cls ? "orange" : "blue"}.`;
  }

  function refresh() { kLabel.textContent = slider.value; drawBackground(+slider.value); }
  slider.addEventListener("input", refresh);
  canvas.addEventListener("pointermove", probe);
  canvas.addEventListener("pointerdown", probe);
  refresh();
})();

// ------------------------------------------------- 3. language-model section
// data/llm-trace.js is written by `python run.py llm-sample` (Phase 9). It
// records, for one generated report, the candidates the model considered at
// every step and which one it picked.
(function llmSection() {
  const T = window.LLM_TRACE, host = document.getElementById("llm-section");
  if (!T || !host) return;
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

  host.append(el("h2", "", "6. RonGPT, the small language model, one token at a time"));
  const intro = el("p");
  intro.textContent = `The study trains its own tiny language model, RonGPT (${T.parameters.toLocaleString("en-US")} parameters), to turn a block of ` +
    "statistics into a short report. It writes one token at a time. At every step it gives each possible next token a " +
    "probability, one token is drawn from the most likely ones, and that token is appended to the input for the next step.";
  host.append(intro);

  const card = el("section", "card");
  card.append(el("h3", "", "Input (the stats block)"));
  const inp = el("div", "tokens");
  for (const t of T.prompt) inp.append(el("span", "", t));
  card.append(inp, el("h3", "", "Output (click a token to see what else the model considered)"));
  const outp = el("div", "tokens"), probs = el("div", "probs"), note = el("p", "small");
  card.append(outp, note, probs);
  host.append(card);

  function select(i) {
    [...outp.children].forEach((c, j) => c.classList.toggle("sel", j === i));
    const step = T.steps[i];
    // Shade each input token by how much attention the model paid to it while
    // choosing this output token (darker = more attention).
    if (step.attention) {
      const peak = Math.max(...step.attention) || 1;
      [...inp.children].forEach((c, j) => {
        const share = (step.attention[j] || 0) / peak;
        c.style.background = `color-mix(in srgb, var(--model) ${Math.round(share * 85)}%, var(--neutral-bg))`;
        c.style.color = share > 0.55 ? "#fff" : "";
        c.title = `attention ${(100 * (step.attention[j] || 0)).toFixed(1)}%`;
      });
    }
    note.textContent = `Step ${i + 1} of ${T.steps.length}. Above: the darker an input token, the more the model looked at it for this step. ` +
      `Below: its top choices for the next token; orange = the one that was drawn.`;
    probs.replaceChildren();
    for (const c of step.candidates) {
      const bar = el("div", "p" + (c.token === step.chosen ? " chosen" : ""));
      bar.style.width = Math.max(1, c.p * 100) + "%";
      const track = el("div"); track.append(bar);
      probs.append(el("span", "", c.token), track, el("span", "", (c.p * 100).toFixed(1) + "%"));
    }
  }
  T.steps.forEach((s, i) => {
    const chip = el("span", "", s.chosen);
    chip.tabIndex = 0;
    chip.addEventListener("click", () => select(i));
    chip.addEventListener("keydown", (e) => { if (e.key === "Enter") select(i); });
    outp.append(chip);
  });
  select(0);

  const fin = el("p", "small");
  fin.textContent = `After the last token, placeholders are replaced by the real numbers and the text is checked: ${T.final}`;
  host.append(fin);
})();
