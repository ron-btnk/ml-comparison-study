// Checks that the browser engine gives exactly the answers Python gave.
//   node tests/test_practicals.js
// Each docs/data/practical_*.js contains "check rows" with scikit-learn's /
// XGBoost's answers. Classes must match exactly; regression values to 1e-6
// relative (1e-5 for XGBoost, which works in 32-bit floats).
const fs = require("fs"), path = require("path"), vm = require("vm");
const Engine = require("../docs/practicals/engine.js");

const dir = path.join(__dirname, "..", "docs", "data");
const files = fs.readdirSync(dir).filter((f) => /^practical_.*\.js$/.test(f));
const sandbox = { window: {} };
vm.createContext(sandbox);
for (const f of files) vm.runInContext(fs.readFileSync(path.join(dir, f), "utf8"), sandbox);

let failed = 0, total = 0;
for (const [key, P] of Object.entries(sandbox.window.PRACTICAL || {})) {
  for (const m of P.models) {
    let bad = 0;
    P.check_X.forEach((row, i) => {
      const out = Engine.predict(m, row), want = m.check[i];
      const ok = P.task === "regression"
        // XGBoost adds its trees in 32-bit floats (about 7 digits); the engine uses 64-bit.
        ? Math.abs(out.value - want) <= (m.type === "xgb" ? 1e-5 : 1e-6) * Math.max(1, Math.abs(want))
        : out.cls === want;
      if (!ok) { bad++; if (bad <= 3) console.log(`   ${key}/${m.name} row ${i}: js ${out.cls ?? out.value} python ${want}`); }
    });
    total++;
    console.log(`${bad ? "FAIL" : "ok  "} ${key.padEnd(9)} ${m.name.padEnd(20)} ${P.check_X.length - bad}/${P.check_X.length} rows agree`);
    if (bad) failed++;
  }
}
if (!total) { console.log("No practical files found. Run:  python run.py practicals"); process.exit(1); }
process.exit(failed ? 1 : 0);
