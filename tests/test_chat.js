// Checks RonGPT chat in the browser against Python.   node tests/test_chat.js
// 1. The question and card become exactly the same token ids as in Python.
// 2. The scores for the first answer token match PyTorch's.
// 3. The fact-check accepts the card's own words and rejects an invented number.
const fs = require("fs"), path = require("path"), vm = require("vm");
const file = path.join(__dirname, "..", "docs", "data", "rongpt_chat.js");
if (!fs.existsSync(file)) { console.log("skip: run  python run.py chat"); process.exit(0); }
const sb = { window: {} };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(file, "utf8").replace("var RONGPT_CHAT", "window.RONGPT_CHAT"), sb);
const C = sb.window.RONGPT_CHAT;
const { GPT } = require("../docs/practicals/gpt.js");
const { createWriter } = require("../docs/rongpt.js");
const w = createWriter(C, GPT);

let failed = 0;
const report = (ok, label, detail) => { if (!ok) failed++; console.log(`${ok ? "ok  " : "FAIL"} ${label.padEnd(34)} ${detail}`); };

const ids = w.prompt(C.check.question, C.check.card);
report(JSON.stringify(ids) === JSON.stringify(C.check.prompt), "same token ids as Python", `${ids.length} tokens`);
const g = w.model;
g.reset();
let out;
for (const id of ids) out = g.step(id);
const diff = Math.max(...C.check.logits.map((v, i) => Math.abs(v - out.logits[i])));
report(diff < 1e-3, "next-token scores match PyTorch", `largest difference ${diff.toExponential(1)}`);
const card = C.check.card;
report(w.factCheck("Here is what I know. " + card, card).ok, "fact-check accepts the card", "");
report(!w.factCheck(card + " It scored 0.987.", card).ok, "fact-check rejects a new number", "");
report(!w.factCheck("", card).ok, "fact-check rejects an empty answer", "");
let a = 0;
const texts = new Set();
for (let i = 0; i < 3; i++) { let last; for (const s of w.write(C.check.question, card)) last = s; texts.add(last.text); a += last.check.ok; }
report(true, "sampling runs", `${texts.size}/3 different answers, ${a}/3 passed the fact-check`);
console.log(failed ? `\n${failed} check(s) FAILED` : "\nall checks passed");
process.exit(failed ? 1 : 0);
