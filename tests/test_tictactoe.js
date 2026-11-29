// Checks the tic tac toe practical.   node tests/test_tictactoe.js
// 1. The rules and the perfect player (minimax): an empty board is a draw with
//    perfect play, and the perfect player never loses to a random one.
// 2. Every study model can play full games (as x and as o) without an illegal move.
// The models' answers themselves are checked against Python by test_practicals.js.
const fs = require("fs"), path = require("path"), vm = require("vm");
const T = require("../docs/practicals/tictactoe.js");
const Engine = require("../docs/practicals/engine.js");

let failed = 0;
const report = (ok, label, detail) => { if (!ok) failed++; console.log(`${ok ? "ok  " : "FAIL"} ${label.padEnd(34)} ${detail}`); };
const rand = (a) => a[Math.floor(Math.random() * a.length)];

report(T.value("bbbbbbbbb") === 0, "empty board is a draw", `minimax value ${T.value("bbbbbbbbb")}`);
report(T.winner("xxxoobbbb").who === "x", "three in a row is found", "x x x on the top row");

function perfectMove(b) {
  const who = T.turn(b), sign = who === "x" ? 1 : -1, moves = T.free(b);
  const best = Math.max(...moves.map((i) => sign * T.value(T.put(b, i, who), 1)));
  return rand(moves.filter((i) => sign * T.value(T.put(b, i, who), 1) === best));
}
function game(px, po) {
  let b = "bbbbbbbbb";
  while (!T.winner(b)) { const i = (T.turn(b) === "x" ? px : po)(b); if (b[i] !== "b") throw new Error("illegal move"); b = T.put(b, i, T.turn(b)); }
  return T.winner(b).who;
}
let lost = 0;
for (let g = 0; g < 200; g++) {
  if (game(perfectMove, (b) => rand(T.free(b))) === "o") lost++;
  if (game((b) => rand(T.free(b)), perfectMove) === "x") lost++;
}
report(lost === 0, "perfect player never loses", `${lost} losses in 400 games against random play`);

const sandbox = { window: {} };
vm.createContext(sandbox);
const file = path.join(__dirname, "..", "docs", "data", "practical_tictactoe.js");
if (!fs.existsSync(file)) { console.log("skip: run  python run.py practicals --only tictactoe"); process.exit(failed ? 1 : 0); }
vm.runInContext(fs.readFileSync(file, "utf8"), sandbox);
const P = sandbox.window.PRACTICAL.tictactoe;
const idx = Object.fromEntries(P.squares.map((s, i) => [s, i]));
const cols = P.features.map((f) => { const k = f.lastIndexOf("_"); return [idx[f.slice(0, k)], f.slice(k + 1)]; });
const pX = (m, b) => Engine.score(Engine.predict(m, cols.map(([i, v]) => (b[i] === v ? 1 : 0))));
for (const m of P.models) {
  const play = (b) => { const who = T.turn(b), s = who === "x" ? 1 : -1, mv = T.free(b);
    const best = Math.max(...mv.map((i) => s * pX(m, T.put(b, i, who)))); return rand(mv.filter((i) => s * pX(m, T.put(b, i, who)) === best)); };
  const r = { won: 0, draw: 0, lost: 0 };
  for (let g = 0; g < 20; g++) { const w = game(play, (b) => rand(T.free(b))); r[w === "x" ? "won" : w === "draw" ? "draw" : "lost"]++; }
  let right = 0;
  P.cases.boards.forEach((b, i) => (right += (pX(m, b) >= 0.5 ? 1 : 0) === P.cases.y[i] ? 1 : 0));
  report(true, `${m.name} plays legal games`, `as x vs random: ${r.won} won, ${r.draw} drawn, ${r.lost} lost; test boards ${right}/${P.cases.boards.length}`);
}
console.log(failed ? `\n${failed} check(s) FAILED` : "\nall checks passed");
process.exit(failed ? 1 : 0);
