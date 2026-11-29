/* Control panel: shows what has been done, starts runs through app.py and
   streams their output. Opened without the app (double-click, GitHub Pages),
   it only shows how to start the app. */
(function () {
  const $ = (s) => document.querySelector(s);
  const DOMAINS = {
    medical: ["Medical diagnosis", "Heart disease, breast cancer, diabetes", "about 5 minutes"],
    daytoday: ["Day-to-day", "House prices, bike demand, spam", "about 1 hour"],
    games: ["Games", "Tic tac toe and ping pong", "about 30 minutes"],
    markets_long: ["Markets, long term", "3 to 12 month direction", "about 30 minutes"],
    markets_short: ["Markets, next day", "3 stocks, 3 currency pairs", "several hours: start it before bed"],
  };
  // "medical_20261111_095603.csv" -> "11 Nov 2026"
  const dateOf = (file) => {
    const m = file && file.match(/_(\d{4})(\d{2})(\d{2})_\d{6}\.csv$/);
    return m ? new Date(+m[1], +m[2] - 1, +m[3]).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : null;
  };

  let online = false, seen = 0, polling = null, lastKey = null;

  async function api(path, body) {
    const opts = body ? { method: "POST", headers: { "Content-Type": "application/json", "X-Study": "1" }, body: JSON.stringify(body) } : {};
    const r = await fetch(path, opts);
    return r.json();
  }

  function drawDomains(st) {
    const host = $("#domains");
    host.replaceChildren();
    for (const [key, [title, what, time]] of Object.entries(DOMAINS)) {
      const s = st ? st.domains[key] : {};
      const card = document.createElement("div");
      card.className = "card tile";
      const when = s.full ? `✓ Full run on ${dateOf(s.full)}` : s.quick ? `Only a quick test so far (${dateOf(s.quick)})` : "Not run yet";
      card.innerHTML = `<h3></h3><p class="small"></p><p class="when ${s.full ? "done" : ""}"></p>
        <div class="buttons"><button data-action="quick:${key}" class="quiet">Quick test</button><button data-action="run:${key}">Full run</button></div>`;
      card.querySelector("h3").textContent = title;
      card.querySelector(".small").textContent = `${what}. Full run: ${time}.`;
      card.querySelector(".when").textContent = when;
      host.append(card);
    }
  }

  function drawStatus(st) {
    drawDomains(st);
    document.querySelectorAll(".when[data-page]").forEach((el) => {
      const t = st.pages[el.dataset.page];
      const label = el.dataset.label || "Last updated";
      el.textContent = t ? `${label}: ${t}` : "Not done yet";
      el.classList.toggle("done", !!t);
    });
    $("#torch-note").hidden = st.torch;
  }

  function setBusy(busy) {
    document.querySelectorAll("button[data-action]").forEach((b) => (b.disabled = busy || !online));
    document.querySelector("button[data-play]").disabled = !online;
    $("#stop").hidden = !busy;
  }

  function showJob(j) {
    const log = $("#log");
    if (j.key !== lastKey || seen === 0) { log.textContent = ""; lastKey = j.key; }
    if (j.lines.length) {
      const stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
      log.textContent += (log.textContent ? "\n" : "") + j.lines.join("\n");
      if (stick) log.scrollTop = log.scrollHeight;
    }
    seen = j.total;
    $("#job-title").textContent = j.label || "Nothing running";
    const state = $("#job-state");
    state.className = "badge " + (j.running ? "run" : j.ok ? "yes" : j.ok === false ? "bad" : "");
    state.textContent = j.running ? "running…" : j.ok ? "done" : j.ok === false ? "stopped or failed" : "";
    setBusy(j.running);
  }

  async function poll() {
    try {
      const was = $("#job-state").textContent === "running…";
      const j = await api(`/api/job?since=${seen}`);
      showJob(j);
      if (was && !j.running) drawStatus(await api("/api/status"));   // a run just ended: refresh the ticks
    } catch { /* app closed: keep the last view */ }
  }

  async function start(action) {
    seen = 0;
    const r = await api("/api/run", { action });
    if (r.error) { alertLine(r.error); return; }
    poll();
  }
  const alertLine = (msg) => { $("#log").textContent += `\n${msg}`; };

  document.addEventListener("click", async (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled) return;
    if (b.dataset.action) start(b.dataset.action);
    else if ("play" in b.dataset) { await api("/api/play", {}); alertLine("Opening the ping pong window (it takes a few seconds)…"); }
    else if (b.id === "stop") api("/api/stop", {});
  });

  (async function init() {
    drawDomains(null);
    try {
      if (location.protocol === "file:") throw new Error("no app");
      const st = await api("/api/status");
      online = true;
      drawStatus(st);
      const j = await api("/api/job?since=0");
      seen = 0; showJob(j);
      polling = setInterval(poll, 1000);
    } catch {
      $("#offline").hidden = false;
      setBusy(false);
    }
  })();
})();
