/* Ping pong: two players, and the inside of both heads.

   The rules are a line-by-line copy of mlstudy/arena.py (Game): same court,
   paddle size and speed, 10 ms ticks, a decision every 40 ms, noisy sensor
   readings for the models. The models are the real fitted ones.

   How to check it objectively
     - Each head counts its decisions and how many were the expert's move
       (the rule the training data came from, computed from the TRUE ball).
     - Hits and misses per side; a miss is marked "reachable" if the paddle
       could still have got there when the ball started its approach.
     - The round-robin plays every pairing in your browser and ranks them. */

(function () {
  "use strict";
  const { el, panel, seg, col, alpha, canvas, text, MONO, pct } = U;
  const PADDLE_HALF = 0.09, PADDLE_SPEED = 1.3, DT = 0.01, THINK_EVERY = 4, POINTS = 5;
  const MOVES = ["down", "stay", "up"];
  const gauss = (r = Math.random) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

  // Exact landing height at the right edge, bounces included (pingpong.py: landing_y).
  function landingY(x, y, vx, vy) {
    const u = y + vy * ((1 - x) / vx), f = ((u % 2) + 2) % 2;
    return f > 1 ? 2 - f : f;
  }
  const expertMove = (b, paddle) => { const t = b[2] > 0 ? landingY(...b) : 0.5; return t > paddle + 0.05 ? 2 : t < paddle - 0.05 ? 0 : 1; };

  class Game {
    constructor(r = Math.random) { this.r = r; this.score = [0, 0]; this.paddles = [0.5, 0.5]; this.rally = 0; this.longest = 0; this.serve(r() < 0.5 ? 1 : -1); }
    serve(dir) {
      const s = 0.7 + 0.2 * this.r(), a = -0.6 + 1.2 * this.r();
      this.ball = [0.5, 0.3 + 0.4 * this.r(), dir * s * Math.cos(a), s * Math.sin(a)]; this.rally = 0;
    }
    view(side) { const [x, y, vx, vy] = this.ball; return side === 1 ? [x, y, vx, vy] : [1 - x, y, -vx, vy]; }
    get over() { return Math.max(...this.score) >= POINTS; }
    step(moves) {
      for (let i = 0; i < 2; i++) this.paddles[i] = Math.min(1 - PADDLE_HALF, Math.max(PADDLE_HALF, this.paddles[i] + (moves[i] - 1) * PADDLE_SPEED * DT));
      let [x, y, vx, vy] = this.ball, ev = null;
      x += vx * DT; y += vy * DT;
      if (y < 0) { y = -y; vy = -vy; ev = "wall"; } else if (y > 1) { y = 2 - y; vy = -vy; ev = "wall"; }
      for (const side of [0, 1]) {
        const edge = side, crossing = side === 0 ? x <= 0 : x >= 1;
        if (crossing && (side === 0 ? vx < 0 : vx > 0)) {
          const off = y - this.paddles[side];
          if (Math.abs(off) <= PADDLE_HALF + 0.01) {
            vx = -vx * 1.06; vy += off * 6; x = 2 * edge - x;
            this.rally++; this.longest = Math.max(this.longest, this.rally); ev = "hit" + side;
          } else { this.score[1 - side]++; this.serve(side === 0 ? 1 : -1); return "miss" + side; }
        }
      }
      vy = Math.max(-1.6, Math.min(1.6, vy)); vx = Math.sign(vx) * Math.min(Math.abs(vx), 1.6);
      this.ball = [x, y, vx, vy];
      return ev;
    }
  }

  // A player: a model, the Program (a hand-written rule, internal name "expert"), random, or you.
  function player(P, name, noise, r = Math.random) {
    const m = P.models.find((mm) => mm.name === name);
    const title = m ? m.title : { expert: "The Program (hand-written rule)", random: "Random", you: "You (keyboard)" }[name];
    return {
      name, model: m, title, last: null,
      decide(ball, paddle) {
        if (name === "random") { this.last = { cls: Math.floor(r() * 3), proba: [1 / 3, 1 / 3, 1 / 3] }; return this.last.cls; }
        if (name === "expert") { this.last = { cls: expertMove(ball, paddle), proba: null, seen: [...ball, paddle] }; return this.last.cls; }
        const [x, y, vx, vy] = ball;
        const seen = [x + noise * gauss(r), y + noise * gauss(r), vx + 1.5 * noise * gauss(r), vy + 1.5 * noise * gauss(r), paddle];
        this.last = Engine.predict(m, seen); this.last.seen = seen;
        return this.last.cls;
      },
    };
  }
  const freshStats = () => ({ decisions: 0, agree: 0, hits: 0, misses: 0, reachable: 0 });

  function mount(host, P) {
    const SIDE = ["#2f8fd8", "#e08a00"];
    const V = {
      key: "pp", features: P.features, classes: P.classes,
      short: (j) => P.labels[P.features[j]].replace(/\s*\(.*\)/, ""),
      colour: (c) => [col("c-down"), col("c-stay"), col("c-up")][c],
      value: (v) => v.toFixed(2), tick: (j, v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2),
    };
    const names = ["you", "expert", "random", ...P.models.map((m) => m.name)];
    const label = (n) => (n === "you" ? "You (keyboard)" : player(P, n, 0).title);
    const pick = (id, sel) => el("select", { id }, ...names.filter((n) => id === "pp-l" || n !== "you").map((n) => el("option", { value: n, selected: n === sel }, label(n))));

    // ------------------------------------------------------------ layout (built once)
    const st = { game: null, bots: [], moves: [1, 1], ticks: 0, paused: true, speed: 1, keys: new Set(), trail: [], owed: 0, last: 0,
      stats: [freshStats(), freshStats()], ax: [[1, 4], [1, 4]], approach: [null, null], headT: 0, fresh: false };
    const selL = pick("pp-l", "knn"), selR = pick("pp-r", "random_forest");
    const btnStart = el("button", { class: "primary", onclick: () => start(true) }, "New match");
    const btnPause = el("button", { onclick: () => setPaused(!st.paused) }, "▶ Play");
    const btnStep = el("button", { onclick: () => { setPaused(true); stepOne(); }, title: "One decision (N)" }, "Step");
    const speed = seg([{ value: 0.25, label: "¼×" }, { value: 0.5, label: "½×" }, { value: 1, label: "1×" }, { value: 2, label: "2×" }], 1, (v) => (st.speed = v));
    const court = el("canvas", { class: "court", tabindex: 0, "aria-label": "Ping pong court" });
    const timeline = el("canvas", { class: "timeline" });
    const status = el("div", { class: "court-status mono" });
    const heads = [0, 1].map((s) => makeHead(s));

    host.append(
      el("p", { class: "lead" }, "Every model learned one thing in the study: ", el("em", {}, "given the ball and my paddle, should I go down, stay or go up?"),
        " Here they play with exactly that, 25 decisions a second, nothing added by hand. Both heads are shown live. ",
        el("span", { class: "muted" }, "You play on the left with ↑/↓ or W/S. Space = play/pause, N = one decision.")),
      U.programNote("pingpong"),
      el("div", { class: "toolbar" }, el("label", {}, el("span", { class: "dot", style: { background: SIDE[0] } }), "Left ", selL),
        el("label", {}, el("span", { class: "dot", style: { background: SIDE[1] } }), "Right ", selR), btnStart, btnPause, btnStep, el("span", { class: "muted" }, "Speed"), speed),
      el("div", { class: "pp-grid" }, heads[0].root, el("div", { class: "pp-mid" }, court, status, legend(), panel("Decision by decision", "last 10 s of game time", timeline,
        el("p", { class: "muted small" }, "One thin bar per decision (25 per second). Green = the expert's move for the true ball, red = a different move. Long red runs right before a miss show where a model lost the point."))), heads[1].root),
      tournamentPanel());
    selL.onchange = selR.onchange = () => start(false);

    function legend() {
      return el("div", { class: "legend muted" }, el("span", {}, "◌ where the ball will really arrive"), el("span", {}, "▲ ● ▼ each paddle's current move"), el("span", {}, "trail = last 0.16 s"));
    }

    function makeHead(side) {
      const h = {};
      h.title = el("h3", { style: { color: SIDE[side] } });
      h.settings = el("div", { class: "muted small" });
      h.stats = el("div", { class: "kpis" });
      h.kpi = {};
      for (const [k, t] of [["agree", "expert's move"], ["decisions", "decisions"], ["hits", "hits"], ["misses", "misses"]]) {
        const v = el("b", { class: "mono" }, "0"); h.kpi[k] = v; h.stats.append(el("div", {}, v, el("span", {}, t)));
      }
      h.seenRows = P.features.map((f) => { const a = el("td", { class: "mono" }), b = el("td", { class: "mono muted" }); return { a, b, tr: el("tr", {}, el("td", {}, V.short(P.features.indexOf(f))), a, b) }; });
      h.seen = el("table", { class: "seen" }, el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", {}, "sees"), el("th", {}, "true"))), el("tbody", {}, ...h.seenRows.map((r) => r.tr)));
      h.bars = MOVES.map((mv) => { const fill = el("i"), v = el("em", { class: "mono" }); return { fill, v, row: el("div", { class: "pbar" }, el("span", {}, mv), el("div", { class: "track" }, fill), v) }; });
      h.confNote = el("div", { class: "muted small" });
      h.gauge = el("canvas", { class: "gauge" });
      h.verdict = el("div", { class: "verdict" });
      h.axes = el("div", { class: "axes small" });
      h.inside = el("canvas", { class: "inside" });
      h.why = el("p", { class: "why" });
      h.insideBox = el("div", {}, el("h4", {}, "Inside the model"), h.axes, h.inside, h.why);
      h.root = el("section", { class: "panel head" }, el("header", {}, h.title), el("div", { class: "panel-body" }, h.settings, h.stats,
        el("h4", {}, "What it sees (noisy sensors) vs the truth"), h.seen,
        el("h4", {}, "How sure it is"), ...h.bars.map((b) => b.row), h.confNote,
        el("h4", {}, "Ball vs paddle"), h.gauge, h.verdict, h.insideBox));
      return h;
    }

    function setupHead(side) {
      const h = heads[side], b = st.bots[side];
      h.title.textContent = (side ? "Right · " : "Left · ") + b.title;
      h.settings.textContent = b.model ? "Study settings: " + (typeof b.model.params === "string" ? b.model.params : Object.entries(b.model.params).map(([k, v]) => `${k}=${typeof v === "number" ? +v.toPrecision(3) : v}`).join(", "))
        : { expert: "Not machine learning: a few lines of hand-written code that work out exactly where the ball will land (bounces included) and move there. No training, no noise, no doubt. It is the rule the training data was made from, so it is the ceiling every model is measured against.", random: "Moves at random. The floor.", you: "Your keys move the left paddle." }[b.name];
      h.insideBox.hidden = !b.model;
      h.axes.replaceChildren();
      if (b.model && b.model.type === "knn") {
        const mk = (k) => el("select", { onchange: (e) => { st.ax[side][k] = +e.target.value; drawHead(side); } },
          ...P.features.map((f, j) => el("option", { value: j, selected: st.ax[side][k] === j }, V.short(j))));
        h.axes.append("Scatter axes: ", mk(0), " × ", mk(1));
      }
    }

    // ------------------------------------------------------------ game loop
    function start(fromButton) {
      st.bots = [player(P, selL.value, P.noise), player(P, selR.value, P.noise)];
      st.game = new Game(); st.moves = [1, 1]; st.ticks = 0; st.trail = []; st.owed = 0;
      st.stats = [freshStats(), freshStats()]; st.approach = [null, null]; st.flash = null; st.hist = [[], []];
      [0, 1].forEach(setupHead);
      decideBoth();
      setPaused(!fromButton);
      court.focus();
    }
    function setPaused(p) { st.paused = p; btnPause.textContent = p ? "▶ Play" : "❚❚ Pause"; st.last = performance.now(); }

    function decideBoth() {
      for (const side of [0, 1]) {
        const b = st.bots[side], view = st.game.view(side), paddle = st.game.paddles[side];
        if (b.name === "you") st.moves[side] = keyMove();
        else {
          st.moves[side] = b.decide(view, paddle);
          const s = st.stats[side], ok = st.moves[side] === expertMove(view, paddle); s.decisions++; if (ok) s.agree++;
          (st.hist[side] = st.hist[side] || []).push(ok ? 1 : 0); if (st.hist[side].length > 250) st.hist[side].shift();
        }
      }
      st.fresh = true;
    }
    function keyMove() {
      const up = st.keys.has("arrowup") || st.keys.has("w"), down = st.keys.has("arrowdown") || st.keys.has("s");
      return up && !down ? 2 : down && !up ? 0 : 1;
    }
    function tick() {
      const g = st.game;
      if (st.ticks % THINK_EVERY === 0) decideBoth();
      else if (st.bots[0].name === "you") st.moves[0] = keyMove();
      // when the ball starts coming at a side, note whether that side can still reach it
      for (const side of [0, 1]) {
        const v = g.view(side);
        if (v[2] > 0 && !st.approach[side]) {
          const land = landingY(...v), need = Math.max(0, Math.abs(land - g.paddles[side]) - PADDLE_HALF) / PADDLE_SPEED;
          st.approach[side] = { reachable: need <= (1 - v[0]) / v[2] };
        }
        if (v[2] <= 0) st.approach[side] = null;
      }
      const ev = g.step(st.moves); st.ticks++;
      st.trail.push([g.ball[0], g.ball[1]]); if (st.trail.length > 16) st.trail.shift();
      if (ev && ev.startsWith("hit")) st.stats[+ev[3]].hits++;
      if (ev && ev.startsWith("miss")) {
        const s = +ev[4], a = st.approach[s];
        st.stats[s].misses++; if (a && a.reachable) st.stats[s].reachable++;
        st.approach = [null, null]; st.trail = [];
        st.flash = { text: `Point to ${st.bots[1 - s].title}${a && a.reachable ? "  (that ball was reachable)" : ""}`, t: 90 };
      }
    }
    function stepOne() { if (!st.game || st.game.over) return; for (let i = 0; i < THINK_EVERY; i++) tick(); st.headT = 0; }

    // ------------------------------------------------------------ drawing
    function drawCourt() {
      const { c, w, h } = canvas(court, court.clientWidth * 0.62), g = st.game;
      const X = (x) => 18 + x * (w - 36), Y = (y) => 14 + (1 - y) * (h - 28);
      c.fillStyle = col("court"); c.fillRect(0, 0, w, h);
      c.strokeStyle = "rgba(255,255,255,.22)"; c.strokeRect(X(0), Y(1), X(1) - X(0), Y(0) - Y(1));
      c.setLineDash([6, 8]); c.beginPath(); c.moveTo(w / 2, Y(1)); c.lineTo(w / 2, Y(0)); c.stroke(); c.setLineDash([]);
      if (!g) return;
      const [x, y, vx] = g.ball, side = vx > 0 ? 1 : 0, v = g.view(side), land = landingY(...v);
      c.strokeStyle = alpha(SIDE[side], 0.55); c.setLineDash([2, 5]); c.beginPath(); c.moveTo(X(x), Y(y)); c.lineTo(X(side), Y(land)); c.stroke(); c.setLineDash([]);
      c.strokeStyle = SIDE[side]; c.lineWidth = 2; c.beginPath(); c.arc(X(side), Y(land), 8, 0, 7); c.stroke(); c.lineWidth = 1;
      st.trail.forEach(([tx, ty], i) => { c.fillStyle = `rgba(255,255,255,${0.04 + 0.35 * i / st.trail.length})`; c.beginPath(); c.arc(X(tx), Y(ty), 1.5 + i * 0.25, 0, 7); c.fill(); });
      for (const s of [0, 1]) {
        c.fillStyle = SIDE[s];
        c.fillRect(X(s) - 5, Y(g.paddles[s] + PADDLE_HALF), 10, Y(g.paddles[s] - PADDLE_HALF) - Y(g.paddles[s] + PADDLE_HALF));
        text(c, ["▼", "●", "▲"][st.moves[s]], X(s) + (s ? -17 : 17), Y(g.paddles[s]), "rgba(255,255,255,.85)", "center", "13px system-ui");
      }
      c.fillStyle = "#fff"; c.beginPath(); c.arc(X(x), Y(y), 6.5, 0, 7); c.fill();
      text(c, String(g.score[0]), w / 2 - 34, 30, SIDE[0], "center", "600 26px system-ui");
      text(c, String(g.score[1]), w / 2 + 34, 30, SIDE[1], "center", "600 26px system-ui");
      if (st.flash && st.flash.t-- > 0) text(c, st.flash.text, w / 2, h / 2 - 46, "#fff", "center", "600 15px system-ui");
      if (g.over) {
        const win = g.score[0] > g.score[1] ? 0 : 1;
        c.fillStyle = "rgba(0,0,0,.6)"; c.fillRect(0, h / 2 - 36, w, 72);
        text(c, `${st.bots[win].title} wins ${g.score[win]}–${g.score[1 - win]}`, w / 2, h / 2 - 8, SIDE[win], "center", "600 22px system-ui");
        text(c, `longest rally ${g.longest} · New match for a rematch`, w / 2, h / 2 + 18, "#ddd", "center");
      } else if (st.paused) text(c, "PAUSED · Space = play · N = one decision", w / 2, h - 26, "#ffd33d", "center", "600 12px system-ui");
      status.textContent = `rally ${g.rally}   longest ${g.longest}   game time ${(st.ticks * DT).toFixed(1)} s   decision every ${THINK_EVERY * DT * 1000} ms`;
    }

    function drawGauge(side) {
      const h = heads[side], g = st.game, { c, w, h: H } = canvas(h.gauge, 108), v = g.view(side);
      const coming = v[2] > 0, target = coming ? landingY(...v) : 0.5, paddle = g.paddles[side];
      const Y = (y) => 8 + (1 - y) * (H - 16), x0 = 14;
      c.fillStyle = col("neutral-bg"); c.fillRect(x0, 8, 22, H - 16);
      c.fillStyle = SIDE[side]; c.fillRect(x0, Y(paddle + PADDLE_HALF), 22, Y(paddle - PADDLE_HALF) - Y(paddle + PADDLE_HALF));
      c.strokeStyle = col("ink"); c.lineWidth = 2; c.beginPath(); c.moveTo(x0 - 6, Y(target)); c.lineTo(x0 + 28, Y(target)); c.stroke(); c.lineWidth = 1;
      c.fillStyle = col("ink"); c.beginPath(); c.arc(x0 + 11, Y(target), 4, 0, 7); c.fill();
      const gap = target - paddle, covered = Math.abs(gap) <= PADDLE_HALF + 0.01;
      const tLeft = coming ? (1 - v[0]) / v[2] : 0, need = Math.max(0, Math.abs(gap) - PADDLE_HALF) / PADDLE_SPEED;
      const tx = x0 + 44;
      if (coming) {
        text(c, `ball arrives at height ${target.toFixed(2)} in ${tLeft.toFixed(2)} s`, tx, 20, col("ink"));
        text(c, `paddle covers ${(paddle - PADDLE_HALF).toFixed(2)}–${(paddle + PADDLE_HALF).toFixed(2)}`, tx, 40, col("ink-2"));
        const verdict = covered ? ["already in place", col("good")] : need <= tLeft ? [`must move ${gap > 0 ? "up" : "down"} ${Math.abs(gap).toFixed(2)}: needs ${need.toFixed(2)} s, has ${tLeft.toFixed(2)} s`, col("good")] : ["cannot get there in time any more", col("bad")];
        text(c, verdict[0], tx, 62, verdict[1], "left", "600 11.5px system-ui");
        const bar = Math.min(1, need / Math.max(tLeft, 1e-6));
        c.fillStyle = col("neutral-bg"); c.fillRect(tx, 80, w - tx - 10, 8);
        c.fillStyle = bar < 1 ? col("good") : col("bad"); c.fillRect(tx, 80, (w - tx - 10) * Math.min(1, bar), 8);
        text(c, "time needed / time left", tx, 98, col("muted"));
      } else {
        text(c, "ball is flying away", tx, 20, col("ink"));
        text(c, "the expert drifts back to the middle (0.50)", tx, 40, col("ink-2"));
      }
      const want = expertMove(v, paddle), chose = st.moves[side];
      h.verdict.className = "verdict " + (chose === want ? "ok" : "bad");
      h.verdict.textContent = chose === want ? `✓ ${MOVES[chose]}: the expert's move` : `✗ ${MOVES[chose]}: the expert would go ${MOVES[want]}`;
    }

    function drawHead(side) {
      const h = heads[side], b = st.bots[side], out = b.last, s = st.stats[side];
      h.kpi.agree.textContent = b.name === "you" ? "–" : s.decisions ? pct(s.agree / s.decisions, 0) : "–";
      h.kpi.decisions.textContent = s.decisions; h.kpi.hits.textContent = s.hits;
      h.kpi.misses.textContent = s.misses + (s.misses ? ` (${s.reachable} reachable)` : "");
      const truth = [...st.game.view(side), st.game.paddles[side]];
      h.seenRows.forEach((r, j) => { r.a.textContent = out && out.seen ? out.seen[j].toFixed(3) : "–"; r.b.textContent = truth[j].toFixed(3); });
      const chose = st.moves[side];
      const probs = out && out.proba ? out.proba : out && out.explain && out.explain.votes ? out.explain.votes.map((v) => v / 3) : MOVES.map((_, k) => (k === chose ? 1 : 0));
      h.bars.forEach((bar, k) => {
        bar.fill.style.width = (probs[k] * 100).toFixed(1) + "%";
        bar.fill.style.background = k === chose ? SIDE[side] : col("axis");
        bar.v.textContent = out && out.explain && out.explain.votes && !out.proba ? `${out.explain.votes[k]}/3 duels` : pct(probs[k], 0);
      });
      h.confNote.textContent = b.name === "you" ? "Your move." : b.name === "expert" ? "A rule: no doubt, no noise." : b.model && b.model.type === "svm" ? "An SVM gives a decision, not a probability: shown is how many of the 3 one-against-one duels each move won." : "";
      drawGauge(side);
      if (b.model && out && out.explain) {
        Viz.inside(h.inside, V, b.model, out, { ax: st.ax[side][0], ay: st.ax[side][1], height: 230 });
        h.why.textContent = Viz.why(V, b.model, out);
      }
    }

    function drawTimeline() {
      const { c, w } = canvas(timeline, 64), x0 = 118, bw = (w - x0 - 48) / 250;
      for (const s of [0, 1]) {
        const y = 6 + s * 28, hist = st.hist[s] || [], b = st.bots[s];
        text(c, b.title.length > 18 ? b.title.slice(0, 17) + "…" : b.title, x0 - 6, y + 10, SIDE[s], "right");
        c.fillStyle = col("neutral-bg"); c.fillRect(x0, y, w - x0 - 48, 20);
        if (b.name === "you") { text(c, "(you)", x0 + 6, y + 10, col("muted")); continue; }
        hist.forEach((ok, i) => { c.fillStyle = ok ? alpha(col("good"), 0.8) : col("bad"); c.fillRect(x0 + (250 - hist.length + i) * bw, y, Math.max(bw - 0.3, 0.8), 20); });
        const recent = hist.slice(-75), r = recent.length ? recent.reduce((a, v) => a + v, 0) / recent.length : 0;
        text(c, recent.length ? pct(r, 0) : "–", w - 4, y + 10, col("ink"), "right", MONO);
      }
    }

    function frame(now) {
      if (!host.isConnected) { window.removeEventListener("keydown", kd); window.removeEventListener("keyup", ku); return; }
      if (st.game && !st.paused && !st.game.over) {
        st.owed += Math.min((now - st.last) / 1000, 0.1) * st.speed;
        while (st.owed >= DT && !st.game.over) { tick(); st.owed -= DT; }
      }
      st.last = now;
      drawCourt();
      if (st.game && st.fresh && now - st.headT > 110) { drawHead(0); drawHead(1); drawTimeline(); st.fresh = false; st.headT = now; }
      requestAnimationFrame(frame);
    }

    const kd = (e) => {
      if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
      const k = e.key.toLowerCase();
      if (["arrowup", "arrowdown", " "].includes(k)) e.preventDefault();
      st.keys.add(k);
      if (k === " ") setPaused(!st.paused);
      if (k === "n") { setPaused(true); stepOne(); }
    };
    const ku = (e) => st.keys.delete(e.key.toLowerCase());
    window.addEventListener("keydown", kd); window.addEventListener("keyup", ku);
    start(false);
    requestAnimationFrame(frame);

    // ------------------------------------------------------------ round-robin
    function tournamentPanel() {
      const out = el("div");
      const btn = el("button", { class: "primary", "data-selftest": "" }, "Run the round-robin");
      const prog = el("progress", { max: 1, value: 0, hidden: true });
      const p = panel("Which model plays best? A round-robin in your browser", "every pair plays twice, swapping sides",
        el("p", {}, "Every player meets every other player twice (once on each side), first to 5, at full speed without drawing. ",
          "Besides wins, each player's ", el("b", {}, "decision accuracy"), " is measured: the share of its decisions that matched the expert's move for the true ball. That is the same thing the study measured on held-out moments, so the two columns can be compared."),
        el("div", { class: "toolbar" }, btn, prog), out);
      btn.onclick = () => {
        btn.disabled = true; prog.hidden = false;
        const players = ["expert", "random", ...P.models.map((m) => m.name)], pairs = [];
        for (let i = 0; i < players.length; i++) for (let j = i + 1; j < players.length; j++) { pairs.push([players[i], players[j]]); pairs.push([players[j], players[i]]); }
        const T = Object.fromEntries(players.map((n) => [n, { won: 0, played: 0, pf: 0, pa: 0, dec: 0, agree: 0, rally: 0 }]));
        const r = U.rng(42);
        U.chunked(pairs.length, (k) => {
          const [a, b] = pairs[k], pa = player(P, a, P.noise, r), pb = player(P, b, P.noise, r), g = new Game(r);
          let ticks = 0, mv = [1, 1];
          while (!g.over && ticks < 40000) {
            if (ticks % THINK_EVERY === 0) {
              [pa, pb].forEach((pl, s) => {
                const v = g.view(s), pd = g.paddles[s]; mv[s] = pl.decide(v, pd);
                const t = T[pl.name]; t.dec++; if (mv[s] === expertMove(v, pd)) t.agree++;
              });
            }
            g.step(mv); ticks++;
          }
          [[a, 0], [b, 1]].forEach(([n, s]) => { const t = T[n]; t.played++; t.pf += g.score[s]; t.pa += g.score[1 - s]; t.rally += g.longest; if (g.score[s] > g.score[1 - s]) t.won++; });
        }, (f) => (prog.value = f), () => {
          btn.disabled = false; prog.hidden = true;
          out.replaceChildren(standings(T), el("p", { class: "muted small" },
            "Why is decision accuracy lower in matches than in the study? The study scored random moments of the simulation. In a match, most decisions are made when the paddle is already close to where it should be, ",
            "where a little sensor noise flips the right move between stay, up and down; and every hit makes the ball 6% faster, beyond the speeds in the training data. The Program scores 100%: it is the rule that defines the right move, which shows the measurement itself is consistent. ",
            "Wins depend on more than accuracy: a wrong move when the ball is far away costs nothing, a wrong move just before it arrives costs the point."));
        });
      };
      if (P.arena) out.append(el("p", { class: "muted small" }, `Click the button to play ${(P.models.length + 2) * (P.models.length + 1)} matches (a few seconds).`));
      return p;
    }
    function standings(T) {
      const rows = Object.entries(T).sort((a, b) => b[1].won - a[1].won || (b[1].pf - b[1].pa) - (a[1].pf - a[1].pa));
      const study = P.study && P.study.models;
      const arena = P.arena && P.arena.table;
      return el("table", { class: "grid-table" },
        el("thead", {}, el("tr", {}, ...["#", "Player", "Won", "Points", "Decision accuracy (here)", "Study: accuracy on held-out moments", "Python arena (won/played)"].map((t) => el("th", {}, t)))),
        el("tbody", {}, ...rows.map(([n, t], i) => {
          const acc = t.dec ? t.agree / t.dec : 0, s = study && study[n] && study[n].accuracy, a = arena && arena[n];
          return el("tr", { class: n === "expert" || n === "random" ? "ref" : "" }, el("td", { class: "mono" }, i + 1), el("td", {}, player(P, n, 0).title),
            el("td", { class: "mono" }, `${t.won}/${t.played}`), el("td", { class: "mono" }, `${t.pf}–${t.pa}`),
            el("td", {}, el("span", { class: "hbar" }, el("i", { style: { width: (acc * 100).toFixed(1) + "%" } })), el("span", { class: "mono" }, pct(acc))),
            el("td", { class: "mono" }, s ? `${pct(s[0])} ± ${pct(s[1])}` : "–"),
            el("td", { class: "mono" }, a ? `${a.won}/${a.played}` : "–"));
        })));
    }
  }

  window.PingPong = { mount, landingY, Game };
})();
