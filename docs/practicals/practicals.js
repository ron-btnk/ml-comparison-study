/* The Practicals page: one hands-on, checkable exercise per topic.
   Each tab loads its data file only when it is opened. */

(function () {
  "use strict";
  const TABS = [
    { key: "pingpong", title: "Ping pong", mount: (h, P) => PingPong.mount(h, P) },
    { key: "tictactoe", title: "Tic tac toe", mount: (h, P) => TicTacToe.mount(h, P) },
    { key: "medical", title: "Heart disease", mount: (h, P) => Medical.mount(h, P) },
    { key: "housing", title: "Housing", mount: (h, P) => Housing.mount(h, P) },
    { key: "markets", title: "Markets", mount: (h, P) => Markets.mount(h, P) },
  ];
  const view = document.getElementById("view"), nav = document.getElementById("tabs");
  const loaded = {};
  const load = (key) => (loaded[key] = loaded[key] || new Promise((ok, fail) => {
    const s = document.createElement("script");
    s.src = `data/practical_${key}.js`; s.onload = ok; s.onerror = () => fail(new Error(key));
    document.body.append(s);
  }));

  function show(key) {
    const tab = TABS.find((t) => t.key === key) || TABS[0];
    [...nav.children].forEach((b) => b.setAttribute("aria-selected", b.dataset.key === tab.key));
    document.body.classList.toggle("arcade", tab.key === "pingpong" || tab.key === "tictactoe");
    try { localStorage.setItem("practical-tab", tab.key); } catch (e) { /* private window */ }
    const host = U.el("div", { class: "practical" }, U.el("p", { class: "muted" }, "Loading the trained models…"));
    view.replaceChildren(host);
    load(tab.key).then(() => {
      const P = (window.PRACTICAL || {})[tab.key];
      if (!P) throw new Error("no data");
      host.replaceChildren();
      if (P.quick) host.append(U.el("p", { class: "banner warn" }, "These models come from a --quick export (smaller forests). Run python run.py practicals for the real ones."));
      tab.mount(host, P);
      if (/selftest/.test(location.search)) setTimeout(() => host.querySelectorAll("[data-selftest]").forEach((b) => b.click()), 300);
    }).catch((e) => {
      console.error(e);
      host.replaceChildren(U.el("div", { class: "banner warn" }, "This practical's data has not been made yet. In PowerShell, in the project folder, run:",
        U.el("pre", {}, "python run.py practicals"), "then reload this page."));
    });
  }

  for (const t of TABS) {
    nav.append(U.el("button", { role: "tab", "data-key": t.key, onclick: () => { history.replaceState(null, "", "#" + t.key); show(t.key); } }, t.title));
  }
  let start = location.hash.slice(1);
  if (!start) try { start = localStorage.getItem("practical-tab"); } catch (e) { /* ignore */ }
  show(start || "pingpong");
})();
