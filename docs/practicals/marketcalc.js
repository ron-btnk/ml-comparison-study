/* Market features, computed in the browser exactly as mlstudy/loaders/markets.py
   (long_term_features) computes them in Python, from the daily closing prices.
   Every feature looks BACKWARDS only: today and earlier days.

     ret_21 / 63 / 126 / 252   return over the last 1, 3, 6, 12 months (trading days)
     vol_63                    standard deviation of the daily returns, last 63 days
     vs_ma200                  today's close vs the average of the last 200 closes
     drawdown_252              today's close vs the highest close of the last 252 days
     is_forex                  1 for a currency pair, 0 for a stock

   The label (what really happened) looks FORWARD: is the close `h` trading
   days later above today's? tests/test_practicals.js checks these features
   against Python's on real dates. */

(function (root) {
  "use strict";

  function features(c, i, forex) {
    if (i < 252) return null;                       // not enough history yet
    const r = (t) => c[t] / c[t - 1] - 1;
    const out = {};
    for (const d of [21, 63, 126, 252]) out["ret_" + d] = c[i] / c[i - d] - 1;
    let m = 0;
    for (let t = i - 62; t <= i; t++) m += r(t);
    m /= 63;
    let v = 0;
    for (let t = i - 62; t <= i; t++) v += (r(t) - m) ** 2;
    out.vol_63 = Math.sqrt(v / 62);                  // pandas: sample standard deviation (n - 1)
    let s = 0;
    for (let t = i - 199; t <= i; t++) s += c[t];
    out.vs_ma200 = c[i] / (s / 200) - 1;
    let hi = -Infinity;
    for (let t = i - 251; t <= i; t++) hi = Math.max(hi, c[t]);
    out.drawdown_252 = c[i] / hi - 1;
    out.is_forex = forex ? 1 : 0;
    return out;
  }

  // What really happened over the next h trading days (null if the data ends first).
  function outcome(c, i, h) {
    if (i + h >= c.length) return null;
    const ret = c[i + h] / c[i] - 1;
    return { ret, up: ret > 0 ? 1 : 0, endIndex: i + h };
  }

  const api = { features, outcome };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.MarketCalc = api;
})(typeof window !== "undefined" ? window : globalThis);
