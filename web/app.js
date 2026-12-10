// RECON v2 front end. Plain JavaScript, no build step.
// The page is served by the API itself; to host the page elsewhere (for
// example GitHub Pages) set window.RECON_API to the API's base URL.
(() => {
  "use strict";
  const API = (window.RECON_API || "").replace(/\/$/, "");
  const $ = (id) => document.getElementById(id);

  const LABEL = {
    planner: "Planning sub-questions",
    retriever: "Searching papers and the web",
    counter_evidence: "Looking for counter-evidence",
    critic: "Scoring reliability",
    retry_retriever: "Searching again with rewritten questions",
    synthesizer: "Writing the cited answer",
  };
  // Five stages shown in the stepper; a retry search counts as Search.
  const STAGES = [
    ["plan", "Plan", ["planner"]],
    ["search", "Search", ["retriever", "retry_retriever"]],
    ["counter", "Counter-evidence", ["counter_evidence"]],
    ["critic", "Critique", ["critic"]],
    ["write", "Write", ["synthesizer"]],
  ];
  const VERDICT = {
    PASS: ["tone-good", "The evidence looks current and consistent."],
    FORCED_PASS: ["tone-warn", "Answered after the maximum number of searches, so the evidence may be thin."],
    STALE: ["tone-warn", "Much of the evidence is old or losing support."],
    CONTRADICTED: ["tone-bad", "Retrieved papers disagree with each other."],
    INSUFFICIENT: ["tone-warn", "Too few relevant papers were found."],
  };
  const SIGNALS = [
    ["CURRENT", "Current"],
    ["FOUNDATIONAL", "Foundational"],
    ["DECLINING", "Declining"],
    ["SUPERSEDED", "Superseded"],
  ];
  const SIGNAL_NAME = Object.fromEntries(SIGNALS);

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (n) => Number(n || 0).toLocaleString("en-US");
  const signalClass = (p) => (p.kind === "counter" ? "s-COUNTER" : p.label ? `s-${p.label}` : "");
  const linkAttrs = 'target="_blank" rel="noopener noreferrer"';

  // ---------- state ----------
  let RESULT = null;
  let SOURCES = [];        // papers then counter-evidence, each with .kind, .idx and .rank
  let VIEW = [];           // SOURCES indexes shown in the open list, in order
  let TAB = "papers";
  let FILTER = "";         // label filter for the papers tab
  let SORT = "rank";
  let READER_ORDER = [];   // SOURCES indexes the reader steps through
  let READER_AT = -1;

  // ---------- Markdown (escaped first, so model output cannot inject HTML) ----------
  let CITE = { bad: new Set(), links: {} };
  function citeTarget(body) {
    // body is already escaped. Index citations such as [3] or [1, 2].
    if (/^\d{1,2}(\s*[,–-]\s*\d{1,2})*$/.test(body)) return CITE.links[body.match(/\d{1,2}/)[0]] || null;
    for (const [text, target] of Object.entries(CITE.links)) {
      if (!/^\d+$/.test(text) && body.includes(text)) return target;
    }
    return null;
  }
  function citeSpan(_, body) {
    const bad = body.split(/;\s*/).some((c) => CITE.bad.has(c.trim()));
    if (bad) return `<span class="cite bad" title="Does not match any retrieved paper">[${body}]</span>`;
    const target = citeTarget(body);
    if (target) return `<button type="button" class="cite" data-target="${esc(target)}" title="Open the cited source">[${body}]</button>`;
    return `<span class="cite">[${body}]</span>`;
  }
  function inline(s) {
    return s
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>")
      .replace(/\[([^\[\]]{1,120})\]/g, citeSpan);
  }
  function markdown(text) {
    const out = [];
    let list = false, para = [];
    const flush = () => { if (para.length) { out.push(`<p>${inline(para.join(" "))}</p>`); para = []; } };
    for (const raw of esc(text).split("\n")) {
      const line = raw.trim();
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      const li = line.match(/^[-*•]\s+(.*)$/) || line.match(/^\d+\.\s+(.*)$/);
      if (h || !line || line === "---") { flush(); if (list) { out.push("</ul>"); list = false; } }
      if (h) out.push(`<h3>${inline(h[2])}</h3>`);
      else if (li) { flush(); if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inline(li[1])}</li>`); }
      else if (line && line !== "---") { if (list) { out.push("</ul>"); list = false; } para.push(line); }
    }
    flush();
    if (list) out.push("</ul>");
    return out.join("");
  }

  // ---------- server status ----------
  // A free host puts the server to sleep when idle; the first request wakes
  // it, which can take a minute. Keep checking for a while before giving up.
  async function health(attempt = 0) {
    const box = $("status"), el = box.querySelector("span");
    const set = (text, cls) => { el.textContent = text; box.className = `status ${cls}`; };
    try {
      const r = await fetch(`${API}/health`);
      if (!r.ok) throw new Error(String(r.status));
      const h = await r.json();
      if (!h.llm_configured) set("Language model not configured", "bad");
      else if (h.daily_remaining === 0) set("Daily demo limit reached. Try again tomorrow.", "bad");
      else set(`Ready: ${h.model || h.provider}`, "ok");
    } catch {
      if (attempt < 9) {
        set("Waking up the server. This can take up to a minute.", "");
        setTimeout(() => health(attempt + 1), 10000);
      } else {
        set("Server not reachable. Try reloading the page later.", "bad");
      }
    }
  }

  // ---------- progress ----------
  function showSteps(done, running) {
    const ms = {};
    for (const d of done) {
      const stage = STAGES.find((s) => s[2].includes(d.node));
      if (stage) ms[stage[0]] = (ms[stage[0]] || 0) + (d.ms || 0);
    }
    const runStage = running && STAGES.find((s) => s[2].includes(running));
    $("steps").innerHTML = STAGES.map(([key, name]) => {
      const cls = runStage && runStage[0] === key ? "run" : key in ms ? "done" : "";
      const t = key in ms ? `${(ms[key] / 1000).toFixed(1)} s` : "";
      return `<li class="${cls}">${esc(name)}<span class="ms">${t}</span></li>`;
    }).join("");
    $("step-now").textContent = running ? `${LABEL[running] || running}...` : "";
    const finished = STAGES.filter(([key]) => key in ms && !(runStage && runStage[0] === key)).length;
    $("bar-fill").style.width = `${Math.min(100, ((finished + (running ? 0.5 : 0)) / STAGES.length) * 100)}%`;
  }

  // ---------- result ----------
  function render(res) {
    RESULT = res;
    const cc = res.citation_check || {};
    CITE = { bad: new Set((cc.ungrounded || []).map((c) => esc(c))), links: {} };
    for (const [k, v] of Object.entries(cc.links || {})) CITE.links[esc(k)] = v;

    SOURCES = [
      ...(res.papers || []).map((p, i) => ({ ...p, kind: "paper", idx: i, rank: i })),
      ...(res.counter_evidence || []).map((p, i) => ({ ...p, kind: "counter", idx: i, rank: i })),
    ];

    const [tone, text] = VERDICT[res.verdict] || ["tone-info", ""];
    const papers = res.papers || [];
    const counter = res.counter_evidence || [];
    const facts = [
      `<li><b>${papers.length}</b> papers</li>`,
      `<li><b>${counter.length}</b> counter-evidence</li>`,
      cc.total ? `<li><b>${cc.grounded} of ${cc.total}</b> citations match a retrieved paper</li>` : "<li>No citations to check</li>",
      `<li><b>${esc(res.retries)}</b> extra searches</li>`,
      `<li><b>${(res.latency_ms / 1000).toFixed(1)} s</b></li>`,
    ];
    $("verdict").style.setProperty("--tone", `var(--${{ "tone-good": "current", "tone-warn": "decline", "tone-bad": "super" }[tone] || "accent"})`);
    $("verdict").innerHTML =
      `<span class="badge ${tone}">${esc(res.verdict || "UNKNOWN")}</span>` +
      `<p class="v-text">${esc(text)} ${esc(res.critic_notes || "")}</p>` +
      `<ul class="facts">${facts.join("")}</ul>`;

    $("answer").innerHTML = markdown(res.answer || "No answer was generated.");
    $("n-papers").textContent = papers.length;
    $("n-counter").textContent = counter.length;
    $("n-web").textContent = (res.web || []).length;
    $("n-claims").textContent = (res.claims || []).length;
    $("result").classList.remove("hidden");  // shown first so the timeline can measure its width
    renderTimeline();
    selectTab("papers");

    const trace = res.trace || [];
    $("trace").innerHTML = '<tr><th>Step</th><th class="n">Time</th><th class="n">LLM calls</th><th class="n">Tokens in / out</th></tr>' +
      trace.map((t) => `<tr><td>${esc(LABEL[t.node] || t.node)}</td><td class="n">${(t.ms / 1000).toFixed(1)} s</td>` +
        `<td class="n">${esc(t.llm_calls)}</td><td class="n">${esc(t.input_tokens)} / ${esc(t.output_tokens)}</td></tr>`).join("");
  }

  function renderTimeline() {
    const box = $("timeline");
    const key = (p) => (p.kind === "counter" ? "COUNTER" : p.label || "NONE");
    const counts = {};
    for (const p of SOURCES) counts[key(p)] = (counts[key(p)] || 0) + 1;
    $("legend").innerHTML = SIGNALS.filter(([k]) => counts[k]).map(([k, name]) =>
      `<span class="s-${k}"><i style="background:var(--c)"></i>${esc(name)} ${counts[k]}</span>`).join("") +
      (counts.COUNTER ? `<span><i class="ring"></i>Counter-evidence ${counts.COUNTER}</span>` : "");

    const items = SOURCES.filter((p) => Number(p.year) > 1900);
    if (!items.length) { box.style.height = ""; box.innerHTML = '<p class="empty">No dated papers.</p>'; return; }
    const years = items.map((p) => Number(p.year));
    let lo = Math.min(...years), hi = Math.max(...years);
    if (hi - lo < 4) { lo -= 2; hi += 2; }
    const x = (y) => 3 + ((y - lo) / (hi - lo)) * 94;  // percent, with margins
    const perTick = box.clientWidth < 560 ? 2 : 1;  // fewer year labels on narrow screens
    const step = (hi - lo > 24 ? 5 : hi - lo > 10 ? 2 : 1) * perTick;
    let ticks = "";
    for (let y = Math.ceil(lo / step) * step; y <= hi; y += step) ticks += `<span class="tl-tick" style="left:${x(y)}%">${y}</span>`;

    // Stack papers from the same year so dots do not hide each other.
    const perYear = {};
    const maxCites = Math.max(1, ...items.map((p) => Number(p.citations) || 0));
    const order = items.slice().sort((a, b) => a.year - b.year);
    const dots = items.map((p) => {
      const y = Number(p.year);
      const level = (perYear[y] = (perYear[y] || 0) + 1) - 1;
      const size = 10 + 16 * (Math.log10(1 + (Number(p.citations) || 0)) / Math.log10(1 + maxCites));
      const label = p.kind === "counter" ? "Counter-evidence" : SIGNAL_NAME[p.label] || "Unscored";
      return `<button type="button" class="dot ${signalClass(p)}${p.kind === "counter" ? " counter" : ""}" data-src="${SOURCES.indexOf(p)}"` +
        ` style="--i:${order.indexOf(p)};left:${x(y)}%;bottom:${8 + level * 22}px;width:${size.toFixed(1)}px;height:${size.toFixed(1)}px"` +
        ` title="${esc(p.title)} (${esc(p.year)}), ${esc(label)}, ${num(p.citations)} citations"` +
        ` aria-label="${esc(p.title)}, ${esc(p.year)}, ${esc(label)}"></button>`;
    });
    const tallest = Math.max(...Object.values(perYear));
    box.style.height = `${Math.max(96, 40 + tallest * 22)}px`;
    box.innerHTML = ticks + dots.join("");
  }

  function renderFilters() {
    const el = $("filters");
    if (TAB !== "papers") { el.innerHTML = ""; return; }
    const present = new Set((RESULT.papers || []).map((p) => p.label).filter(Boolean));
    const opts = [["", "All"], ...SIGNALS.filter(([k]) => present.has(k))];
    el.innerHTML = opts.map(([k, name]) =>
      `<button type="button" class="chip" data-filter="${k}" aria-pressed="${FILTER === k}">${esc(name)}</button>`).join("");
  }

  function sortRows(rows) {
    const by = {
      rank: (a, b) => a.rank - b.rank,
      year: (a, b) => (b.year || 0) - (a.year || 0),
      cites: (a, b) => (b.citations || 0) - (a.citations || 0),
      rel: (a, b) => (b.reliability ?? -1) - (a.reliability ?? -1),
    }[SORT];
    return rows.slice().sort(by);
  }

  function paperRow(p, n) {
    const lbl = p.kind === "counter" ? '<span class="lbl">Counter</span>'
      : p.label ? `<span class="lbl">${esc(SIGNAL_NAME[p.label] || p.label)}</span>` : "";
    const who = (p.authors || []).length ? `${esc(p.authors[0])}${p.authors.length > 1 ? " et al." : ""}, ` : "";
    const rel = p.reliability != null
      ? `<span class="mini" title="Reliability"><span class="mini-bar"><span style="width:${Math.round(Math.max(0, Math.min(1, p.reliability)) * 100)}%"></span></span>${Number(p.reliability).toFixed(2)}</span>`
      : "";
    return `<li style="--i:${Math.min(n, 12)}"><button type="button" class="row ${signalClass(p)}" data-src="${SOURCES.indexOf(p)}">` +
      `<span class="t">${esc(p.title)}</span>` +
      `<span class="m">${lbl}<span>${who}${esc(p.year)}</span><span>${num(p.citations)} cites</span>${rel}</span></button></li>`;
  }

  function renderList() {
    const list = $("list");
    $("list-tools").classList.toggle("hidden", TAB === "claims" || TAB === "web");
    if (TAB === "claims") {
      list.innerHTML = (RESULT.claims || []).map((c) =>
        `<li class="static">${esc(c.text)}<span class="m">${c.flagged ? '<span class="flag">Contested</span>, ' : ""}` +
        `${esc(c.confidence)} confidence, from ${esc(c.source_title)} (${esc(c.source_year)})</span></li>`).join("") ||
        '<li class="empty">No claims were extracted.</li>';
      return;
    }
    if (TAB === "web") {
      list.innerHTML = (RESULT.web || []).map((w, i) =>
        `<li class="static">[W${i + 1}] ${w.url ? `<a href="${esc(w.url)}" ${linkAttrs}>${esc(w.title)}</a>` : esc(w.title)}` +
        `<span class="m">${esc(w.snippet)}</span></li>`).join("") || '<li class="empty">No web results were used.</li>';
      return;
    }
    const kind = TAB === "counter" ? "counter" : "paper";
    const rows = sortRows(SOURCES.filter((p) => p.kind === kind && (!FILTER || p.label === FILTER)));
    VIEW = rows.map((p) => SOURCES.indexOf(p));
    list.innerHTML = rows.map(paperRow).join("") ||
      `<li class="empty">${kind === "counter" ? "No counter-evidence was found." : "No papers match this filter."}</li>`;
    // Dim the timeline dots that the label filter hides.
    document.querySelectorAll("#timeline .dot").forEach((d) => {
      d.classList.toggle("dim", !!FILTER && !VIEW.includes(Number(d.dataset.src)));
    });
  }

  function selectTab(tab) {
    TAB = tab;
    FILTER = "";
    document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === tab)));
    moveInk();
    renderFilters(); renderList();
  }
  function moveInk() {
    const t = document.querySelector('.tab[aria-selected="true"]'), ink = document.querySelector(".tab-ink");
    if (t && ink) { ink.style.left = `${t.offsetLeft + 8}px`; ink.style.width = `${t.offsetWidth - 16}px`; }
  }

  // ---------- reader ----------
  function citedIn(p) {
    if (p.kind !== "paper") return [];
    const target = `P${p.idx + 1}`;
    const keys = Object.entries(CITE.links).filter(([, v]) => v === target).map(([k]) => k);
    if (!keys.length) return [];
    // Sentences, taken line by line so headings and bullets stay separate.
    const sentences = esc(RESULT.answer || "").split("\n")
      .map((l) => l.trim()).filter((l) => l && !l.startsWith("#") && l !== "---")
      .flatMap((l) => l.split(/(?<=[.!?])\s+(?=[A-Z])/));
    const hit = (s) => [...s.matchAll(/\[([^\[\]]{1,120})\]/g)].some((m) =>
      citeTarget(m[1]) === target || keys.some((k) => m[1].includes(k) && !/^\d+$/.test(k)));
    return sentences.filter(hit).slice(0, 4).map((s) => inline(s.replace(/^[-*•#\s]+/, "")));
  }

  function reference(p) {
    const a = p.authors || [];
    const who = a.length > 2 ? `${a[0]} et al.` : a.join(" and ");
    return `${who ? who + " " : ""}(${p.year}). ${p.title}.${p.doi ? ` https://doi.org/${p.doi}` : ""}`;
  }

  function openReader(i, order) {
    READER_ORDER = order && order.includes(i) ? order : SOURCES.map((_, k) => k);
    READER_AT = READER_ORDER.indexOf(i);
    drawReader();
    const dlg = $("reader");
    if (!dlg.open) dlg.showModal();
  }

  function drawReader() {
    const p = SOURCES[READER_ORDER[READER_AT]];
    const n = READER_ORDER.length;
    $("r-pos").textContent = `${READER_AT + 1} of ${n}`;
    $("r-prev").disabled = READER_AT <= 0;
    $("r-next").disabled = READER_AT >= n - 1;

    const kind = p.kind === "counter"
      ? '<span class="lbl">Counter-evidence</span><span>Found by the search for critiques and failed replications</span>'
      : `<span class="lbl">${esc(SIGNAL_NAME[p.label] || "Unscored")}</span><span>Paper ${p.idx + 1} of ${(RESULT.papers || []).length} retrieved</span>`;
    const rel = p.reliability != null
      ? `<div class="r-score"><span class="big">${Number(p.reliability).toFixed(2)}</span>` +
        `<span class="meter-bar" title="Reliability score from 0 to 1"><span style="width:${Math.round(Math.max(0, Math.min(1, p.reliability)) * 100)}%"></span></span>` +
        `<p class="r-why">${esc(p.reason || "Reliability score from 0 to 1.")}</p></div>`
      : "";
    const authors = (p.authors || []).length ? `<p class="r-authors">${esc(p.authors.join(", "))}</p>` : "";
    const source = { semantic_scholar: "Semantic Scholar", openalex: "OpenAlex" }[p.source] || p.source || "";
    const cited = citedIn(p);
    const L = p.links || {};
    const links = [
      L.doi && `<a class="btn primary" href="${esc(L.doi)}" ${linkAttrs}>Open paper</a>`,
      L.semantic_scholar && `<a class="btn" href="${esc(L.semantic_scholar)}" ${linkAttrs}>Semantic Scholar</a>`,
      L.openalex && `<a class="btn" href="${esc(L.openalex)}" ${linkAttrs}>OpenAlex</a>`,
      L.scholar && `<a class="btn" href="${esc(L.scholar)}" ${linkAttrs}>Find PDF on Google Scholar</a>`,
      '<button type="button" class="btn" id="r-copy">Copy reference</button>',
    ].filter(Boolean).join("");

    const body = $("r-body");
    body.className = `r-body ${signalClass(p)}`;
    void body.offsetWidth;  // restart the swap animation
    body.classList.add("swap");
    body.innerHTML =
      `<div class="r-kind">${kind}</div>` +
      `<h2 id="r-title">${esc(p.title)}</h2>${authors}` +
      `<p class="r-meta">${esc(p.year)}, ${num(p.citations)} citations${source ? `, via ${esc(source)}` : ""}</p>` +
      rel +
      (cited.length ? `<h3>Cited in the answer</h3><ul class="r-cited">${cited.map((s) => `<li>${s}</li>`).join("")}</ul>` : "") +
      "<h3>Abstract</h3>" +
      (p.abstract ? `<p class="abstract">${esc(p.abstract)}</p>` : '<p class="muted">The source returned no abstract. Open the paper to read it.</p>') +
      `<div class="r-links">${links}</div>`;
    body.scrollTop = 0;
    $("r-copy").addEventListener("click", (e) => copyText(reference(p), e.currentTarget, "Copied"));
  }

  function stepReader(d) {
    const next = READER_AT + d;
    if (next < 0 || next >= READER_ORDER.length) return;
    READER_AT = next;
    drawReader();
  }

  // ---------- copy / download ----------
  async function copyText(text, btn, done) {
    const old = btn.textContent;
    try { await navigator.clipboard.writeText(text); btn.textContent = done; }
    catch { btn.textContent = "Copy failed"; }
    setTimeout(() => { btn.textContent = old; }, 1600);
  }
  function answerMarkdown() {
    const r = RESULT;
    const refs = (r.papers || []).map((p, i) => `${i + 1}. ${reference(p)}`).join("\n");
    return `# ${$("q").value.trim()}\n\nVerdict: ${r.verdict}\n\n${r.answer}\n\n## Papers\n${refs}\n`;
  }

  // ---------- run ----------
  async function run(question, decay) {
    $("error").classList.add("hidden");
    $("result").classList.add("hidden");
    $("progress").classList.remove("hidden");
    const done = [];
    showSteps(done, "planner");
    const r = await fetch(`${API}/research/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, decay, session_id: sessionStorage.getItem("recon-session") || null }),
    });
    if (!r.ok) {
      let detail = `Request failed (${r.status}).`;
      try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : detail; } catch { /* not JSON */ }
      throw new Error(detail);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "", got = false;
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = (block.match(/^event: (.*)$/m) || [])[1];
        const data = (block.match(/^data: (.*)$/m) || [])[1];
        if (!ev || !data) continue;
        const payload = JSON.parse(data);
        if (ev === "step") {
          if (payload.node !== "session_loader") done.push(payload);
          showSteps(done, payload.next);
        } else if (ev === "result") {
          got = true;
          showSteps(done, null);
          setTimeout(() => $("progress").classList.add("hidden"), 600);  // step times stay in Run details
          if (payload.session_id) sessionStorage.setItem("recon-session", payload.session_id);
          render(payload);
        } else if (ev === "error") {
          throw new Error(payload.detail || "The pipeline failed.");
        }
      }
    }
    if (!got) throw new Error("The connection closed before a result arrived. Try again.");
  }

  // ---------- wiring ----------
  const q = $("q"), go = $("go");
  q.addEventListener("input", () => { $("count").textContent = `${q.value.length} / 500`; });
  document.querySelectorAll(".ex").forEach((b) => b.addEventListener("click", () => {
    q.value = b.textContent; q.dispatchEvent(new Event("input")); q.focus();
  }));
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("ask").requestSubmit();
  });
  $("ask").addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = q.value.trim();
    if (!question) return;
    go.disabled = true; go.classList.add("busy"); go.querySelector(".go-label").textContent = "Researching";
    try { await run(question, $("decay").value); }
    catch (err) {
      $("progress").classList.add("hidden");
      $("error").textContent = err.message || String(err);
      $("error").classList.remove("hidden");
    }
    finally { go.disabled = false; go.classList.toggle("busy", false); go.querySelector(".go-label").textContent = "Research"; }
  });

  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => selectTab(t.dataset.tab)));
  $("filters").addEventListener("click", (e) => {
    const b = e.target.closest("[data-filter]");
    if (b) { FILTER = b.dataset.filter; renderFilters(); renderList(); }
  });
  $("sort").addEventListener("change", (e) => { SORT = e.target.value; renderList(); });
  $("list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-src]");
    if (b) openReader(Number(b.dataset.src), VIEW);
  });
  $("timeline").addEventListener("click", (e) => {
    const b = e.target.closest("[data-src]");
    if (!b) return;
    const order = SOURCES.map((_, k) => k).filter((k) => Number(SOURCES[k].year) > 1900)
      .sort((a, c) => SOURCES[a].year - SOURCES[c].year);
    openReader(Number(b.dataset.src), order);
  });
  $("answer").addEventListener("click", (e) => {
    const b = e.target.closest("button.cite");
    if (!b) return;
    const t = b.dataset.target, n = Number(t.slice(1)) - 1;
    if (t[0] === "P" && SOURCES[n] && SOURCES[n].kind === "paper") {
      openReader(n, SOURCES.map((_, k) => k).filter((k) => SOURCES[k].kind === "paper"));
    } else if (t[0] === "W") {
      const w = (RESULT.web || [])[n];
      if (w && w.url) window.open(w.url, "_blank", "noopener,noreferrer");
    }
  });
  $("copy").addEventListener("click", (e) => copyText(RESULT.answer || "", e.currentTarget, "Copied"));
  $("download").addEventListener("click", () => {
    const blob = new Blob([answerMarkdown()], { type: "text/markdown" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "recon-answer.md" });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("r-prev").addEventListener("click", () => stepReader(-1));
  $("r-next").addEventListener("click", () => stepReader(1));
  function closeReader() {
    const dlg = $("reader");
    if (!dlg.open || dlg.classList.contains("closing")) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { dlg.close(); return; }
    dlg.classList.add("closing");
    setTimeout(() => { dlg.classList.toggle("closing", false); dlg.close(); }, 200);
  }
  $("r-close").addEventListener("click", closeReader);
  $("reader").addEventListener("cancel", (e) => { e.preventDefault(); closeReader(); });
  $("reader").addEventListener("click", (e) => { if (e.target === $("reader")) closeReader(); });
  $("reader").addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") stepReader(-1);
    if (e.key === "ArrowRight") stepReader(1);
  });
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { if (RESULT) { renderTimeline(); renderList(); moveInk(); } }, 150);
  });
  health();
})();
