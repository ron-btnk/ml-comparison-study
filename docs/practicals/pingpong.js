/* Ping pong in the browser: two players, and the inside of both heads.

   The game rules are a line-by-line copy of mlstudy/arena.py (Game class):
   same court, paddle size and speed, 10 ms ticks, a decision every 40 ms,
   noisy "sensor" readings for the models. The models are the real fitted
   ones, exported by `python run.py practicals` and run by engine.js.

   For each AI player the page shows, live:
     - what it sees (the 5 noisy numbers)
     - how sure it is about down / stay / up
     - a gauge: where the ball will REALLY arrive vs where the paddle is,
       and whether the move it picked is the expert's move
     - "inside the model": the picture from viz.js (KNN neighbours, tree path, ...) */

(function () {
  "use strict";
  const PADDLE_HALF = 0.09, PADDLE_SPEED = 1.3, DT = 0.01, THINK_EVERY = 4, POINTS_TO_WIN = 5;
  const MOVES = ["down", "stay", "up"];
  const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

  // Exact landing height at the right edge, bounces included (pingpong.py: landing_y).
  function landingY(x, y, vx, vy) {
    const unfolded = y + vy * ((1 - x) / vx);
    const folded = ((unfolded % 2) + 2) % 2;
    return folded > 1 ? 2 - folded : folded;
  }

  class Game {
    constructor() { this.score = [0, 0]; this.paddles = [0.5, 0.5]; this.rally = 0; this.longest = 0; this.serve(Math.random() < 0.5 ? 1 : -1); }
    serve(dir) {
      const speed = 0.7 + 0.2 * Math.random(), angle = -0.6 + 1.2 * Math.random();
      this.ball = [0.5, 0.3 + 0.4 * Math.random(), dir * speed * Math.cos(angle), speed * Math.sin(angle)];
      this.rally = 0;
    }
    view(side) { const [x, y, vx, vy] = this.ball; return side === 1 ? [x, y, vx, vy] : [1 - x, y, -vx, vy]; }
    get over() { return Math.max(...this.score) >= POINTS_TO_WIN; }
    step(moves) {
      moves.forEach((m, i) => { this.paddles[i] = Math.min(1 - PADDLE_HALF, Math.max(PADDLE_HALF, this.paddles[i] + (m - 1) * PADDLE_SPEED * DT)); });
      let [x, y, vx, vy] = this.ball, ev = null;
      x += vx * DT; y += vy * DT;
      if (y < 0) { y = -y; vy = -vy; ev = "wall"; } else if (y > 1) { y = 2 - y; vy = -vy; ev = "wall"; }
      for (const [side, edge] of [[0, 0], [1, 1]]) {
        const crossing = side === 0 ? x <= edge : x >= edge;
        if (crossing && (side === 0 ? vx < 0 : vx > 0)) {
          const off = y - this.paddles[side];
          if (Math.abs(off) <= PADDLE_HALF + 0.01) {
            vx = -vx * 1.06; vy += off * 6; x = 2 * edge - x;
            this.rally++; this.longest = Math.max(this.longest, this.rally); ev = "hit" + side;
          } else {
            this.score[1 - side]++; this.serve(side === 0 ? 1 : -1);
            return "point" + (1 - side);
          }
        }
      }
      vy = Math.max(-1.6, Math.min(1.6, vy));
      vx = Math.sign(vx) * Math.min(Math.abs(vx), 1.6);
      this.ball = [x, y, vx, vy];
      return ev;
    }
  }

  // A player: a model, the expert rule, random, or you.
  function makeBot(P, name) {
    const m = P.models.find((mm) => mm.name === name);
    return {
      name, model: m, last: null,
      title: m ? m.title : { expert: "The Expert (exact rule)", random: "Random Rick", you: "You (keyboard)" }[name],
      decide(ball, paddle) {
        const [x, y, vx, vy] = ball;
        if (name === "random") { this.last = { cls: Math.floor(Math.random() * 3), proba: [1 / 3, 1 / 3, 1 / 3] }; return this.last.cls; }
        if (name === "expert") {
          const target = vx > 0 ? landingY(x, y, vx, vy) : 0.5;
          const cls = target > paddle + 0.05 ? 2 : target < paddle - 0.05 ? 0 : 1;
          this.last = { cls, proba: null, seen: [x, y, vx, vy, paddle] };
          return cls;
        }
        const n = 0.02;   // sensor_noise in config.yaml, as in arena.py
        const seen = [x + n * gauss(), y + n * gauss(), vx + 1.5 * n * gauss(), vy + 1.5 * n * gauss(), paddle];
        this.last = Engine.predict(m, seen); this.last.seen = seen;
        return this.last.cls;
      },
    };
  }

  const COL = ["#1f9bd6", "#e08a00"];

  function mount(host, P) {
    const players = ["you", "expert", "random"].concat(P.models.map((m) => m.name));
    const opt = (sel) => players.map((p) => `<option value="${p}" ${p === sel ? "selected" : ""}>${p === "you" ? "You (keyboard)" : (P.models.find((m) => m.name === p) || {}).title || makeBot(P, p).title}</option>`).join("");
    host.innerHTML = `
      <p class="lead">Every model learned one thing in the study: <em>given the ball and my paddle, should I go down, stay or go up?</em>
        Here they use exactly that answer, 25 times a second, to play. Nothing is added by hand. Pick two players and
        watch both heads at once. <span class="small">Keys: ↑/↓ or W/S (you play left) · Space pause · N one decision step · +/− speed.</span></p>
      <div class="pp-controls">
        <label>Left <select id="pp-l">${opt("knn")}</select></label>
        <label>Right <select id="pp-r">${opt("random_forest")}</select></label>
        <button id="pp-start" class="primary">Start match</button>
        <button id="pp-pause">Pause</button><button id="pp-step">Step</button>
        <label>Speed <input id="pp-speed" type="range" min="0.1" max="3" step="0.1" value="1"> <span id="pp-sv">1.0×</span></label>
      </div>
      <div class="pp-grid">
        <section class="card head" id="head0"></section>
        <div class="pp-court"><canvas id="pp-canvas" width="640" height="420" aria-label="Ping pong court"></canvas>
          <p class="small" id="pp-status"></p></div>
        <section class="card head" id="head1"></section>
      </div>`;
    const canvas = host.querySelector("#pp-canvas"), ctx = canvas.getContext("2d");
    const st = { game: null, bots: [], moves: [1, 1], ticks: 0, paused: false, speed: 1, keys: new Set(), trail: [], owed: 0, last: 0, outs: [null, null], ax: [[1, 4], [1, 4]] };

    function headHtml(side) {
      const b = st.bots[side];
      const knn = b.model && b.model.type === "knn";
      const axSel = (k) => P.features.map((f, j) => `<option value="${j}" ${j === st.ax[side][k] ? "selected" : ""}>${P.labels[f].replace(/\s*\(.*\)/, "")}</option>`).join("");
      return `<h3 style="color:${COL[side]}">${side ? "Right" : "Left"}: ${b.title}</h3>
        <p class="small">${b.model ? "Study settings: " + (typeof b.model.params === "string" ? b.model.params : Object.entries(b.model.params).map(([k, v]) => `${k}=${typeof v === "number" ? +v.toPrecision(3) : v}`).join(", ")) : b.name === "expert" ? "Follows the exact rule the training data came from. Sees the true ball, no noise. The ceiling." : b.name === "random" ? "Moves at random. The floor." : "Your keys move the left paddle."}</p>
        <div class="seen"></div>
        <h4>How sure it is</h4><div class="conf"></div>
        <h4>Ball vs paddle</h4><canvas class="gauge" height="120"></canvas><p class="verdict small"></p>
        ${b.model ? `<h4>Inside the model</h4>
          ${knn ? `<div class="axes small">Picture axes: <select data-k="0">${axSel(0)}</select> × <select data-k="1">${axSel(1)}</select></div>` : ""}
          <canvas class="inside"></canvas><p class="why small"></p>` : ""}`;
    }

    function start() {
      st.bots = [makeBot(P, host.querySelector("#pp-l").value), makeBot(P, host.querySelector("#pp-r").value)];
      if (st.bots[1].name === "you") { st.bots[1] = makeBot(P, "expert"); host.querySelector("#pp-r").value = "expert"; }
      st.game = new Game(); st.moves = [1, 1]; st.ticks = 0; st.trail = []; st.paused = false; st.owed = 0; st.last = performance.now(); st.outs = [null, null];
      [0, 1].forEach((s) => {
        const el = host.querySelector("#head" + s); el.innerHTML = headHtml(s);
        el.querySelectorAll(".axes select").forEach((sel) => sel.addEventListener("change", () => { st.ax[s][+sel.dataset.k] = +sel.value; drawHead(s); }));
      });
      st.moves = [decide(0), decide(1)]; st.fresh = true; st.headT = 0;   // a first decision, so both heads show something
      canvas.focus();
    }

    function decide(side) {
      const b = st.bots[side];
      if (b.name === "you") {
        const up = st.keys.has("arrowup") || st.keys.has("w"), down = st.keys.has("arrowdown") || st.keys.has("s");
        return up && !down ? 2 : down && !up ? 0 : 1;
      }
      return b.decide(st.game.view(side), st.game.paddles[side]);
    }

    function tick() {
      const g = st.game, think = st.ticks % THINK_EVERY === 0;
      if (think) { st.moves = [decide(0), decide(1)]; st.fresh = true; }
      else if (st.bots[0].name === "you") st.moves[0] = decide(0);
      const ev = g.step(st.moves); st.ticks++;
      st.trail.push(g.ball.slice(0, 2)); if (st.trail.length > 16) st.trail.shift();
      if (ev && ev.startsWith("point")) { st.trail = []; st.flash = { text: `Point to ${st.bots[+ev.slice(-1)].title}`, t: 80 }; }
    }

    // -------------------------------------------------------------- drawing
    const X = (x) => 20 + x * (canvas.width - 40), Y = (y) => 20 + (1 - y) * (canvas.height - 40);
    function drawCourt() {
      const g = st.game, c = ctx, W = canvas.width, H = canvas.height;
      c.fillStyle = Viz.css("--court") ; c.fillRect(0, 0, W, H);
      c.strokeStyle = "rgba(255,255,255,.25)"; c.strokeRect(20, 20, W - 40, H - 40);
      c.setLineDash([8, 8]); c.beginPath(); c.moveTo(W / 2, 20); c.lineTo(W / 2, H - 20); c.stroke(); c.setLineDash([]);
      if (!g) return;
      const [x, y, vx, vy] = g.ball;
      // dotted line to where the ball will really arrive, in the colour of the player it is heading to
      const side = vx > 0 ? 1 : 0, v = g.view(side), land = landingY(...v);
      c.strokeStyle = COL[side] + "88"; c.setLineDash([3, 5]); c.beginPath(); c.moveTo(X(x), Y(y));
      c.lineTo(X(side), Y(land)); c.stroke(); c.setLineDash([]);
      c.fillStyle = COL[side] + "55"; c.beginPath(); c.arc(X(side), Y(land), 7, 0, 7); c.fill();
      st.trail.forEach(([tx, ty], i) => { c.fillStyle = `rgba(255,255,255,${0.05 + 0.4 * i / st.trail.length})`; c.beginPath(); c.arc(X(tx), Y(ty), 2 + i * 0.25, 0, 7); c.fill(); });
      [0, 1].forEach((s) => {
        c.fillStyle = COL[s];
        c.fillRect(X(s) - 5, Y(g.paddles[s] + PADDLE_HALF), 10, Y(g.paddles[s] - PADDLE_HALF) - Y(g.paddles[s] + PADDLE_HALF));
        // the move it chose, as an arrow beside the paddle
        const m = st.moves[s], ax = X(s) + (s ? -18 : 18), ay = Y(g.paddles[s]);
        c.fillStyle = "rgba(255,255,255,.85)"; c.font = "16px system-ui"; c.textAlign = "center"; c.textBaseline = "middle";
        c.fillText(["▼", "•", "▲"][m], ax, ay);
      });
      c.fillStyle = "#fff"; c.beginPath(); c.arc(X(x), Y(y), 7, 0, 7); c.fill();
      c.font = "600 20px system-ui"; c.textAlign = "center";
      c.fillStyle = COL[0]; c.fillText(`${g.score[0]}`, W / 2 - 40, 44);
      c.fillStyle = COL[1]; c.fillText(`${g.score[1]}`, W / 2 + 40, 44);
      if (st.flash && st.flash.t-- > 0) { c.fillStyle = "#fff"; c.font = "600 18px system-ui"; c.fillText(st.flash.text, W / 2, H / 2 - 50); }
      if (g.over) {
        const w = g.score[0] > g.score[1] ? 0 : 1;
        c.fillStyle = "rgba(0,0,0,.55)"; c.fillRect(0, H / 2 - 40, W, 80);
        c.fillStyle = COL[w]; c.font = "600 26px system-ui"; c.fillText(`${st.bots[w].title} wins ${g.score[w]}–${g.score[1 - w]}`, W / 2, H / 2 - 6);
        c.fillStyle = "#ddd"; c.font = "13px system-ui"; c.fillText(`longest rally ${g.longest} · press Start for a rematch`, W / 2, H / 2 + 22);
      }
      if (st.paused) { c.fillStyle = "#ffd33d"; c.font = "600 14px system-ui"; c.fillText("PAUSED · N = one decision · Space = resume", W / 2, H - 34); }
      host.querySelector("#pp-status").textContent = `rally ${g.rally} · longest ${g.longest} · game time ${(st.ticks * DT).toFixed(1)} s`;
    }

    function drawGauge(cv, side) {
      const g = st.game, { c, w, h } = Viz.setup(cv, 120), [bx, by, vx, vy] = g.view(side);
      const pad = 10, Yg = (v) => h - pad - v * (h - 2 * pad), coming = vx > 0;
      const target = coming ? landingY(bx, by, vx, vy) : 0.5;
      // the edge of the court, drawn as a vertical strip
      c.fillStyle = Viz.css("--neutral-bg"); c.fillRect(40, pad, 26, h - 2 * pad);
      c.fillStyle = COL[side]; c.fillRect(40, Yg(g.paddles[side] + PADDLE_HALF), 26, Yg(g.paddles[side] - PADDLE_HALF) - Yg(g.paddles[side] + PADDLE_HALF));
      c.strokeStyle = Viz.css("--ink"); c.lineWidth = 2; c.beginPath(); c.moveTo(30, Yg(target)); c.lineTo(76, Yg(target)); c.stroke(); c.lineWidth = 1;
      c.fillStyle = Viz.css("--ink"); c.beginPath(); c.arc(53, Yg(target), 5, 0, 7); c.fill();
      const gap = target - g.paddles[side], reach = Math.abs(gap) <= PADDLE_HALF + 0.01;
      const tLeft = coming ? (1 - bx) / vx : null;
      const need = Math.max(0, Math.abs(gap) - PADDLE_HALF) / PADDLE_SPEED;
      const lines = coming
        ? [`ball arrives at height ${target.toFixed(2)} in ${tLeft.toFixed(2)} s`,
           `paddle centre ${g.paddles[side].toFixed(2)}: ${reach ? "already covers it" : `${Math.abs(gap).toFixed(2)} ${gap > 0 ? "below" : "above"} it`}`,
           reach ? "safe if it stays" : need <= tLeft ? `still reachable (needs ${need.toFixed(2)} s)` : "too late: cannot get there in time"]
        : ["ball is flying away", "the expert drifts back to the middle (0.50)", ""];
      lines.forEach((t, i) => Viz.label(c, t, 88, 26 + i * 24, i === 2 ? (coming && !reach && need > tLeft ? "#d6455d" : Viz.css("--good")) : Viz.css("--ink-2")));
      const want = target > g.paddles[side] + 0.05 ? 2 : target < g.paddles[side] - 0.05 ? 0 : 1;
      return want;
    }

    function drawHead(side) {
      const b = st.bots[side], el = host.querySelector("#head" + side), out = b.last;
      if (!el || !st.game) return;
      const want = drawGauge(el.querySelector(".gauge"), side), chose = st.moves[side];
      const v = el.querySelector(".verdict");
      v.innerHTML = chose === want ? `<b class="ok">✓ ${MOVES[chose]}</b>: same move as the expert`
        : `<b class="bad">✗ ${MOVES[chose]}</b>: the expert would go <b>${MOVES[want]}</b>`;
      el.querySelector(".seen").innerHTML = out && out.seen
        ? `<h4>What it sees${b.name === "expert" ? " (exact)" : " (noisy sensors)"}</h4><table class="nums">${P.features.map((f, j) => `<tr><td>${P.labels[f].replace(/\s*\(.*\)/, "")}</td><td>${out.seen[j].toFixed(3)}</td></tr>`).join("")}</table>`
        : b.name === "you" ? "<p class='small'>Your eyes and your keys.</p>" : "";
      const conf = el.querySelector(".conf");
      if (b.name === "you") conf.innerHTML = `<p class="small">You chose <b>${MOVES[chose]}</b>.</p>`;
      else if (out && out.proba) conf.innerHTML = MOVES.map((mv, k) => `<div class="bar"><span>${mv}</span><i style="width:${(out.proba[k] * 100).toFixed(0)}%;background:${k === chose ? COL[side] : "var(--axis)"}"></i><em>${(out.proba[k] * 100).toFixed(0)}%</em></div>`).join("");
      else if (out && out.explain && out.explain.votes) conf.innerHTML = MOVES.map((mv, k) => `<div class="bar"><span>${mv}</span><i style="width:${out.explain.votes[k] * 50}%;background:${k === chose ? COL[side] : "var(--axis)"}"></i><em>${out.explain.votes[k]} of 2 duels</em></div>`).join("") + "<p class='small'>An SVM gives a choice, not a percentage.</p>";
      else conf.innerHTML = `<p class="small">Rule-based: no doubt, it simply picks <b>${MOVES[chose]}</b>.</p>`;
      if (b.model && out && out.explain) {
        Viz.inside(el.querySelector(".inside"), P, b.model, out, { ax: st.ax[side][0], ay: st.ax[side][1] });
        el.querySelector(".why").textContent = Viz.text(P, b.model, out);
      }
    }

    function frame(now) {
      if (!host.isConnected) return;   // the tab was switched: stop
      if (st.game && !st.paused && !st.game.over) {
        st.owed += Math.min((now - st.last) / 1000, 0.1) * st.speed;
        while (st.owed >= DT && !st.game.over) { tick(); st.owed -= DT; }
      }
      st.last = now;
      drawCourt();
      // the heads are redrawn after each decision, at most ~12 times a second to keep the page smooth
      if (st.game && st.fresh && now - (st.headT || 0) > 80) { drawHead(0); drawHead(1); st.fresh = false; st.headT = now; }
      requestAnimationFrame(frame);
    }

    host.querySelector("#pp-start").onclick = start;
    host.querySelector("#pp-pause").onclick = () => { st.paused = !st.paused; };
    host.querySelector("#pp-step").onclick = () => { st.paused = true; stepOne(); };
    host.querySelector("#pp-speed").oninput = (e) => { st.speed = +e.target.value; host.querySelector("#pp-sv").textContent = st.speed.toFixed(1) + "×"; };
    function stepOne() { if (!st.game) return; for (let i = 0; i < THINK_EVERY; i++) tick(); st.fresh = true; st.headT = 0; }
    canvas.tabIndex = 0;
    const onKey = (e, down) => {
      if (!host.isConnected) return;
      const k = e.key.toLowerCase();
      if (["arrowup", "arrowdown", " "].includes(k) && document.activeElement.tagName !== "SELECT") e.preventDefault();
      if (down) {
        st.keys.add(k);
        if (k === " ") st.paused = !st.paused;
        if (k === "n") { st.paused = true; stepOne(); }
        if (k === "+" || k === "=") st.speed = Math.min(3, st.speed * 1.5);
        if (k === "-") st.speed = Math.max(0.1, st.speed / 1.5);
      } else st.keys.delete(k);
    };
    window.addEventListener("keydown", (e) => onKey(e, true));
    window.addEventListener("keyup", (e) => onKey(e, false));
    start();
    st.paused = !/autoplay/.test(location.search);   // start paused so the reader can look first (?autoplay to skip)
    st.fresh = true;
    requestAnimationFrame(frame);
  }

  window.PingPong = { mount, landingY };
})();
