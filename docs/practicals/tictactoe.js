/* Tic tac toe: play against the study's models (or a perfect player).

   What the models know
     In the study, each model learned ONE thing from 766 finished boards:
     "has x won on this board?" (the UCI Tic-Tac-Toe Endgame data).
     They never saw a half-finished board and were never taught to play.

   How a model plays anyway
     For every free square it imagines the board after that move and asks
     itself "how likely is it that x has won here?". Playing x it picks the
     square with the highest answer, playing o the lowest. A model that only
     learned to RECOGNISE three in a row can still find a winning move, but
     it does not look ahead, so it often misses a block. That gap, between
     judging a board and planning, is the point of the exercise.

   Objective checks
     - the perfect player (minimax) never loses: try it
     - each model's verdict on every board where a game ended, against the truth
     - every model's accuracy on the unseen test boards, next to the study's number */

(function () {
  "use strict";
  const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

  // ------------------------------------------------------------ rules
  function winner(b) {
    for (const [a, c, d] of LINES) if (b[a] !== "b" && b[a] === b[c] && b[a] === b[d]) return { who: b[a], line: [a, c, d] };
    return b.includes("b") ? null : { who: "draw", line: [] };
  }
  const free = (b) => [...b].map((v, i) => (v === "b" ? i : -1)).filter((i) => i >= 0);
  const put = (b, i, who) => b.slice(0, i) + who + b.slice(i + 1);
  const turn = (b) => ([...b].filter((v) => v === "x").length > [...b].filter((v) => v === "o").length ? "o" : "x");

  // Minimax: try every possible continuation. +10 = x wins, -10 = o wins, 0 = draw.
  // Quicker wins count more (10 - depth), so the perfect player does not dawdle.
  const memo = new Map();
  function value(b, depth = 0) {
    const w = winner(b);
    if (w) return w.who === "x" ? 10 - depth : w.who === "o" ? depth - 10 : 0;
    const key = b + depth;
    if (memo.has(key)) return memo.get(key);
    const who = turn(b), vals = free(b).map((i) => value(put(b, i, who), depth + 1));
    const v = who === "x" ? Math.max(...vals) : Math.min(...vals);
    memo.set(key, v);
    return v;
  }

  function mount(host, P) {
    const { el, panel, seg, pct } = U;
    // The models read a board as 27 zeros and ones: for each square, "is it x / o / blank?".
    const sqIndex = Object.fromEntries(P.squares.map((s, i) => [s, i]));
    const cols = P.features.map((f) => { const k = f.lastIndexOf("_"); return [sqIndex[f.slice(0, k)], f.slice(k + 1)]; });
    const encode = (b) => cols.map(([i, v]) => (b[i] === v ? 1 : 0));
    const pX = (m, b) => Engine.score(Engine.predict(m, encode(b)));      // the model's "x has won" probability
    const short = (m) => U.MODEL_SHORT[m.name] || m.title;

    const opponents = [{ value: "perfect", label: "The Program (minimax, never loses)" }, { value: "random", label: "Random" },
      ...P.models.map((m) => ({ value: m.name, label: `${m.title} (study model)` }))];
    const st = { you: "x", opp: "random_forest", board: "bbbbbbbbb", over: null, hints: true,
      tally: {}, judged: Object.fromEntries(P.models.map((m) => [m.name, { right: 0, total: 0 }])), endings: 0 };

    // Each empty square: what the opponent thinks of the board after a move there.
    function opinions(b) {
      const who = turn(b), out = {};
      for (const i of free(b)) {
        const nb = put(b, i, who);
        if (st.opp === "perfect") out[i] = { v: value(nb, 1), text: (v) => (v > 0 ? "x wins" : v < 0 ? "o wins" : "draw") };
        else if (st.opp !== "random") out[i] = { v: pX(P.models.find((m) => m.name === st.opp), nb), text: (v) => pct(v, 0) };
      }
      return out;
    }
    function choose(b) {
      const who = turn(b), moves = free(b);
      if (st.opp === "random") return moves[Math.floor(Math.random() * moves.length)];
      const op = opinions(b), sign = who === "x" ? 1 : -1;
      const best = Math.max(...moves.map((i) => sign * op[i].v));
      const top = moves.filter((i) => Math.abs(sign * op[i].v - best) < 1e-9);   // equal choices: pick one at random
      return top[Math.floor(Math.random() * top.length)];
    }

    // ------------------------------------------------------------ layout
    const youSeg = seg([{ value: "x", label: "I play x (I start)" }, { value: "o", label: "I play o" }], st.you, (v) => { st.you = v; newGame(); });
    const oppSel = el("select", { onchange: (e) => { st.opp = e.target.value; newGame(); } },
      ...opponents.map((o) => el("option", { value: o.value, selected: o.value === st.opp }, o.label)));
    const hintBox = el("input", { type: "checkbox", checked: true, onchange: (e) => { st.hints = e.target.checked; render(); } });
    const grid = el("div", { class: "ttt-grid", role: "grid", "aria-label": "Tic tac toe board" });
    const cells = Array.from({ length: 9 }, (_, i) => {
      const c = el("button", { class: "ttt-cell", "aria-label": P.squares[i].replace("_", " "), onclick: () => play(i) });
      grid.append(c);
      return c;
    });
    const status = el("p", { class: "ttt-status" });
    const tallyBox = el("div", { class: "small" });
    const judges = el("div", { class: "verdicts" });
    const judgeNote = el("p", { class: "muted small" });
    const judgedBox = el("table", { class: "ttt-table" });

    host.append(
      el("p", { class: "lead" }, "In the study, six models learned one thing from ", el("b", {}, `${P.n_train} finished boards`),
        ": has x won? Here they play. For each free square a model imagines the board after the move and asks itself ",
        el("em", {}, "\"how likely is it that x has won here?\""), ". It never looks further ahead. Play them, then try The Program, which cannot be beaten."),
      U.programNote("tictactoe"),
      el("div", { class: "toolbar" }, youSeg, el("label", {}, "Opponent: ", oppSel),
        el("button", { class: "primary", "data-selftest": "", onclick: () => newGame() }, "New game"),
        el("label", { class: "check" }, hintBox, "Show what the opponent thinks of each square")),
      el("div", { class: "three" },
        panel("Board", "x always moves first", grid, status, tallyBox),
        panel("The six judges", "has x won on this board? bar = probability", judgeNote, judges),
        panel("Were the judges right?", "every board where one of your games ended", judgedBox)),
      checkPanel());

    // ------------------------------------------------------------ game
    function newGame() {
      st.board = "bbbbbbbbb"; st.over = null;
      if (st.you === "o") st.board = put(st.board, choose(st.board), "x");
      render();
    }
    function play(i) {
      if (st.over || st.board[i] !== "b" || turn(st.board) !== st.you) return;
      st.board = put(st.board, i, st.you);
      if (!finish()) {
        st.board = put(st.board, choose(st.board), turn(st.board));
        finish();
      }
      render();
    }
    function finish() {
      const w = winner(st.board);
      if (!w) return false;
      st.over = w;
      const t = (st.tally[st.opp] = st.tally[st.opp] || { won: 0, draw: 0, lost: 0 });
      t[w.who === "draw" ? "draw" : w.who === st.you ? "won" : "lost"]++;
      // Grade every judge on the final board (the kind of board it was trained on).
      st.endings++;
      for (const m of P.models) {
        const said = pX(m, st.board) >= 0.5, truth = w.who === "x";
        st.judged[m.name].total++; st.judged[m.name].right += said === truth ? 1 : 0;
      }
      return true;
    }

    function render() {
      const b = st.board, w = st.over, yourTurn = !w && turn(b) === st.you;
      const hints = st.hints && !w && st.opp !== "random" ? opinions(b) : {};
      cells.forEach((c, i) => {
        c.textContent = b[i] === "b" ? "" : b[i];
        c.className = "ttt-cell" + (b[i] !== "b" ? " " + b[i] : "") + (w && w.line.includes(i) ? " win" : "");
        c.disabled = !yourTurn || b[i] !== "b";
        if (b[i] === "b" && hints[i] !== undefined) c.append(el("span", { class: "ttt-hint" }, hints[i].text(hints[i].v)));
      });
      const oppName = opponents.find((o) => o.value === st.opp).label;
      status.textContent = w ? (w.who === "draw" ? "Draw." : w.who === st.you ? "You won!" : `${oppName} won.`)
        : yourTurn ? `Your move (${st.you}).` : "…";
      tallyBox.replaceChildren(...Object.entries(st.tally).map(([k, t]) =>
        el("div", {}, `${opponents.find((o) => o.value === k).label}: `, el("b", {}, `${t.won} won · ${t.draw} drawn · ${t.lost} lost`), " (you)")));
      if (st.hints && st.opp !== "random" && !w) tallyBox.append(el("p", { class: "muted" },
        st.opp === "perfect" ? "Small print in a square: the outcome with perfect play if x or o moved there next."
          : "Small print in a square: the opponent's estimate that x has won once the next move goes there."));

      // the judges, on the current board
      judgeNote.textContent = w ? `Game over: ${w.who === "draw" ? "a draw, so x has not won" : `${w.who} won`}. This is the kind of board the models were trained on, so their verdicts can be checked.`
        : "The game is not finished. The models only ever saw finished boards, so this is a question they were never trained on.";
      judges.replaceChildren(...P.models.map((m) => {
        const p = pX(m, b), said = p >= 0.5, truth = w ? w.who === "x" : null;
        return el("div", { class: "ttt-judge" + (truth === null ? "" : said === truth ? " right" : " wrong") },
          el("span", { class: "name" }, m.title),
          el("span", { class: "ttt-bar" }, el("i", { style: { width: `${(p * 100).toFixed(1)}%` } })),
          el("span", { class: "mono" }, pct(p, 0)),
          el("span", { class: "small" }, said ? "x has won" : "x has not won", truth === null ? "" : said === truth ? " ✓" : " ✗"));
      }));
      judgedBox.replaceChildren(el("tr", {}, el("th", {}, "Model"), el("th", { class: "right" }, "Right"), el("th", { class: "right" }, "Share")),
        ...P.models.map((m) => { const j = st.judged[m.name]; return el("tr", {}, el("td", {}, short(m)), el("td", { class: "right mono" }, `${j.right}/${j.total}`), el("td", { class: "right mono" }, j.total ? pct(j.right / j.total, 0) : "–")); }));
      if (!st.endings) judgedBox.append(el("tr", {}, el("td", { colspan: 3, class: "muted small" }, "Finish a game to grade them.")));
    }

    // ------------------------------------------------------------ check on the unseen boards
    function checkPanel() {
      const boards = P.cases.boards, y = P.cases.y;
      const rows = P.models.map((m) => {
        let right = 0;
        boards.forEach((b, i) => { right += (pX(m, b) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0; });
        const s = P.study && P.study.models[m.name] && P.study.models[m.name].accuracy;
        return el("tr", {}, el("td", {}, m.title), el("td", { class: "right mono" }, `${right}/${boards.length}`),
          el("td", { class: "right mono" }, pct(right / boards.length, 1)),
          el("td", { class: "right mono" }, s ? `${pct(s[0], 1)} ± ${pct(s[1], 1)}` : "–"));
      });
      return panel("Check: the boards the models never saw", `${boards.length} finished boards from the test part`,
        el("table", { class: "ttt-table" }, el("tr", {}, el("th", {}, "Model"), el("th", { class: "right" }, "Right"), el("th", { class: "right" }, "Accuracy here"),
          el("th", { class: "right" }, P.study ? `Study (${P.study.seeds} seeds)` : "Study")), ...rows),
        el("p", { class: "muted small" }, "Judging a finished board is easy for most of them. Playing well is a different skill: a model that is right on ",
          "almost every finished board can still lose to you, because it never learned to look ahead."));
    }

    newGame();
  }

  const api = { mount, winner, value, free, put, turn };
  if (typeof module !== "undefined" && module.exports) module.exports = api;   // for tests in Node
  else window.TicTacToe = api;
})();
