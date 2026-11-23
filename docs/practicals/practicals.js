/* The Practicals page: one hands-on exercise per topic.

   Each tab loads its data file only when opened (the ping pong and house
   price files are large because they contain whole forests of trees). */

(function () {
  "use strict";
  const TABS = [
    { key: "pingpong", title: "🏓 Games: ping pong", file: "data/practical_pingpong.js", mount: (h, P) => PingPong.mount(h, P) },
    { key: "medical", title: "🩺 Medical", file: "data/practical_medical.js", mount: (h, P) => Lab.mount(h, P) },
    { key: "daytoday", title: "🏠 Day-to-day", file: "data/practical_daytoday.js", mount: (h, P) => Lab.mount(h, P) },
    { key: "markets", title: "📈 Markets", file: "data/practical_markets.js", mount: (h, P) => Lab.mount(h, P) },
    { key: "rongpt", title: "✍️ RonGPT (language model)", file: "data/llm-trace.js", mount: (h) => rongpt(h) },
  ];
  const view = document.getElementById("view"), nav = document.getElementById("tabs");
  const loaded = {};

  function load(file) {
    if (!loaded[file]) loaded[file] = new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = file; s.onload = ok; s.onerror = () => fail(new Error(file));
      document.body.append(s);
    });
    return loaded[file];
  }

  function show(key) {
    const tab = TABS.find((t) => t.key === key) || TABS[0];
    [...nav.children].forEach((b) => b.setAttribute("aria-selected", b.dataset.key === tab.key));
    try { localStorage.setItem("practical-tab", tab.key); } catch (e) { /* private window: fine */ }
    const host = document.createElement("div");
    host.innerHTML = "<p class='small'>Loading the trained models…</p>";
    view.replaceChildren(host);
    load(tab.file).then(() => {
      const P = tab.key === "rongpt" ? null : (window.PRACTICAL || {})[tab.key];
      if (tab.key !== "rongpt" && !P) throw new Error("no data");
      host.innerHTML = "";
      tab.mount(host, P);
      // ?selftest presses the buttons once (used to check the page with a headless browser)
      if (/selftest/.test(location.search)) ["#lab-real", "#lab-test", "#rg-next", "#rg-draw"].forEach((id) => host.querySelector(id)?.click());
    }).catch(() => {
      host.innerHTML = `<p class="banner warn">The data for this practical has not been made yet. In PowerShell, in the project folder:<br>
        <code>python run.py ${tab.key === "rongpt" ? "llm-sample" : "practicals"}</code><br>then reload this page.</p>`;
    });
  }

  TABS.forEach((t) => {
    const b = document.createElement("button");
    b.textContent = t.title; b.dataset.key = t.key; b.setAttribute("role", "tab");
    b.onclick = () => { history.replaceState(null, "", "#" + t.key); show(t.key); };
    nav.append(b);
  });
  let start = location.hash.slice(1);
  if (!start) try { start = localStorage.getItem("practical-tab"); } catch (e) { /* ignore */ }
  show(start || "pingpong");

  // ------------------------------------------------------------ RonGPT
  // A recorded generation (data/llm-trace.js, from `python run.py llm-sample`),
  // replayed step by step. The temperature slider shows what sampling does:
  // it reshapes the model's probabilities before one token is drawn.
  function rongpt(host) {
    const T = window.LLM_TRACE;
    let i = 0, temp = 0.8, drawn = [];
    host.innerHTML = `
      <p class="lead">RonGPT writes a report one token (word piece) at a time. At every step it scores every token it knows,
        turns the scores into probabilities, and one token is <b>drawn at random</b> from the likely ones. Step through a
        real generation and try drawing tokens yourself at different temperatures.</p>
      ${T.verified ? "" : `<p class="banner warn">This recording failed the fact-check, so the dashboard would show the template report
        instead (that is the safety net working). Its probabilities are still RonGPT's real ones.</p>`}
      <div class="lab rg">
        <section class="card"><h3>What it reads (input)</h3><div class="tokens" id="rg-in"></div>
          <p class="small">Shading = attention: how much the model looked at each input token for the current step.</p>
          <h3>What it has written so far</h3><div class="tokens" id="rg-out"></div>
          <div class="row"><button id="rg-prev">◀ Back</button><button class="primary" id="rg-next">Next token ▶</button><button id="rg-play">Play all</button></div>
        </section>
        <section class="card"><h3 id="rg-step"></h3>
          <label class="slider"><span>Temperature: <b id="rg-tv"></b> (low = careful, high = adventurous)</span>
            <input type="range" id="rg-t" min="0.1" max="2" step="0.05" value="0.8"></label>
          <div id="rg-c"></div>
          <div class="row"><button id="rg-draw">Draw a token at this temperature</button></div>
          <p class="small" id="rg-drawn"></p>
        </section>
      </div>
      <p class="small">RonGPT: ${T.parameters.toLocaleString("en-US")} parameters, variant "${T.variant}". Probabilities shown are
        the top candidates only; the temperature is applied to those and they are scaled to add up to 100%.</p>`;
    const $ = (id) => host.querySelector(id);
    const chip = (t, cls = "") => `<span class="${cls}">${t.replace(/</g, "&lt;")}</span>`;
    function reshape(cands) {
      const w = cands.map((c) => Math.pow(c.p, 1 / temp)), s = w.reduce((a, b) => a + b, 0);
      return cands.map((c, k) => ({ token: c.token, p: w[k] / s, orig: c.p }));
    }
    function render() {
      const step = T.steps[i], peak = Math.max(...step.attention) || 1;
      $("#rg-in").innerHTML = T.prompt.map((t, j) => {
        const a = (step.attention[j] || 0) / peak;
        return `<span title="attention ${((step.attention[j] || 0) * 100).toFixed(1)}%" style="background:color-mix(in srgb, var(--model) ${Math.round(a * 85)}%, var(--neutral-bg));${a > 0.55 ? "color:#fff" : ""}">${t.replace(/</g, "&lt;")}</span>`;
      }).join("");
      $("#rg-out").innerHTML = T.steps.slice(0, i).map((s) => chip(s.chosen)).join("") + chip("?", "sel");
      $("#rg-step").textContent = `Step ${i + 1} of ${T.steps.length}: which token comes next?`;
      $("#rg-tv").textContent = temp.toFixed(2);
      const rs = reshape(step.candidates), mx = Math.max(...rs.map((c) => c.p));
      $("#rg-c").innerHTML = `<div class="probs">${rs.map((c) => `<span>${c.token.replace(/</g, "&lt;")}</span>
        <div><div class="p${c.token === step.chosen ? " chosen" : ""}" style="width:${(100 * c.p) / mx}%"></div></div>
        <span>${(c.p * 100).toFixed(1)}%</span>`).join("")}</div>
        <p class="small">Orange = the token RonGPT actually drew in this recording.</p>`;
      $("#rg-drawn").textContent = drawn.length ? "Your draws: " + drawn.join(" · ") : "";
    }
    $("#rg-t").oninput = (e) => { temp = +e.target.value; drawn = []; render(); };
    $("#rg-next").onclick = () => { i = Math.min(T.steps.length - 1, i + 1); drawn = []; render(); };
    $("#rg-prev").onclick = () => { i = Math.max(0, i - 1); drawn = []; render(); };
    $("#rg-draw").onclick = () => {
      const rs = reshape(T.steps[i].candidates);
      let r = Math.random(), k = 0;
      while (k < rs.length - 1 && (r -= rs[k].p) > 0) k++;
      drawn.push(rs[k].token); render();
    };
    let timer = null;
    $("#rg-play").onclick = () => {
      if (timer) { clearInterval(timer); timer = null; return; }
      timer = setInterval(() => { if (!host.isConnected || i >= T.steps.length - 1) { clearInterval(timer); timer = null; return; } i++; drawn = []; render(); }, 250);
    };
    render();
  }
})();
