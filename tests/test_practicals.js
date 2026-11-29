// Checks that the browser gives exactly the answers Python gave.
//   node tests/test_practicals.js
//
// 1. Every model in docs/data/practical_*.js: its "check rows" carry the
//    answers scikit-learn / XGBoost gave. Classes must match exactly;
//    numbers to 1e-6 relative (1e-5 for XGBoost, which adds in 32-bit floats).
// 2. Markets: the features computed in JavaScript match pandas on real dates.
const fs = require("fs"), path = require("path"), vm = require("vm");
const Engine = require("../docs/practicals/engine.js");
const MarketCalc = require("../docs/practicals/marketcalc.js");

const dir = path.join(__dirname, "..", "docs", "data");
const files = fs.readdirSync(dir).filter((f) => /^practical_.*\.js$/.test(f));
const sandbox = { window: {} };
vm.createContext(sandbox);
for (const f of files) vm.runInContext(fs.readFileSync(path.join(dir, f), "utf8"), sandbox);
const ALL = sandbox.window.PRACTICAL || {};

let failed = 0, total = 0;
function report(ok, label, detail) {
  total++; if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${label.padEnd(34)} ${detail}`);
}

function checkModels(label, models, rows, task) {
  for (const m of models) {
    let bad = 0;
    rows.forEach((row, i) => {
      const out = Engine.predict(m, row), want = m.check[i];
      const ok = task === "regression"
        ? Math.abs(out.value - want) <= (m.type === "xgb" ? 1e-5 : 1e-6) * Math.max(1, Math.abs(want))
        : out.cls === want;
      if (!ok) { bad++; if (bad <= 3) console.log(`   ${label}/${m.name} row ${i}: js ${out.cls ?? out.value} python ${want}`); }
    });
    report(!bad, `${label} ${m.name}`, `${rows.length - bad}/${rows.length} rows agree`);
  }
}

for (const [key, P] of Object.entries(ALL)) {
  if (P.models) checkModels(key, P.models, P.check_X, P.task);
  if (key === "markets") {
    for (const [h, H] of Object.entries(P.horizons)) checkModels(`markets ${h}`, H.models, H.check_X, "classification");
    let worst = 0;
    for (const ch of P.feature_checks) {
      const S = P.series[ch.ticker], c = Engine.decode(S.close);
      const f = MarketCalc.features(c, ch.i, S.forex), names = P.horizons[Object.keys(P.horizons)[0]].features;
      names.slice(0, ch.x.length).forEach((n, j) => { if (ch.x[j] !== null) worst = Math.max(worst, Math.abs(f[n] - ch.x[j]) / Math.max(1e-3, Math.abs(ch.x[j]))); });
    }
    report(worst < 1e-9, "markets features vs pandas", `${P.feature_checks.length} dates, largest relative difference ${worst.toExponential(1)}`);
  }
}
if (!total) { console.log("No practical files found. Run:  python run.py practicals"); process.exit(1); }
console.log(`\n${total - failed} of ${total} checks passed.`);
process.exit(failed ? 1 : 0);
