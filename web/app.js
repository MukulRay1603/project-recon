// RECON front end. Plain JavaScript, no build step.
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
    verifier: "Checking the answer against the papers",
  };
  // Stages shown in the stepper; a retry search counts as Search.
  const STAGES = [
    ["plan", "Plan", ["planner"]],
    ["search", "Search", ["retriever", "retry_retriever"]],
    ["counter", "Disagree", ["counter_evidence"]],
    ["critic", "Critique", ["critic"]],
    ["write", "Write", ["synthesizer"]],
    ["verify", "Check", ["verifier"]],
  ];
  const SUPPORT = {
    SUPPORTED: ["v-good", "Backed"],
    PARTIAL: ["v-warn", "Partly backed"],
    NOT_SUPPORTED: ["v-bad", "Not backed"],
    UNCHECKED: ["v-none", "Not judged"],
    NO_TEXT: ["v-none", "No text to check"],
  };
  const VERDICT = {
    PASS: ["tone-good", "The evidence looks current and consistent.", "Evidence current"],
    FORCED_PASS: ["tone-warn", "Answered after the maximum number of searches, so the evidence may be thin.", "Limited evidence"],
    STALE: ["tone-warn", "Much of the evidence is old or losing support.", "Evidence dated"],
    CONTRADICTED: ["tone-bad", "Retrieved papers disagree with each other.", "Evidence contested"],
    INSUFFICIENT: ["tone-warn", "Too few relevant papers were found.", "Not enough evidence"],
  };
  const SIGNALS = [
    ["CURRENT", "Current"],
    ["FOUNDATIONAL", "Foundational"],
    ["DECLINING", "Declining"],
    ["SUPERSEDED", "Superseded"],
    ["RETRACTED", "Retracted"],
  ];
  const SIGNAL_NAME = Object.fromEntries(SIGNALS);

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (n) => Number(n || 0).toLocaleString("en-US");
  const yr = (y) => (Number(y) > 0 ? String(y) : "n.d.");
  const signalClass = (p) => (p.retracted ? "s-RETRACTED" : p.kind === "counter" ? "s-COUNTER" : p.label ? `s-${p.label}` : "");
  const webUrl = (u) => (/^https?:\/\//i.test(u || "") ? u : "");  // only web addresses become links
  const linkAttrs = 'target="_blank" rel="noopener noreferrer"';

  // ---------- state ----------
  let RESULT = null;
  let ASKED = "";          // the question the shown result answers
  let SOURCES = [];        // papers then counter-evidence, each with .kind, .idx and .rank
  let VIEW = [];           // SOURCES indexes shown in the open list, in order
  let TAB = "papers";
  let FILTER = "";         // label filter for the papers tab
  let SORT = "rank";
  let READER_ORDER = [];   // SOURCES indexes the reader steps through
  let READER_AT = -1;
  // Storage can be blocked (cookies turned off, old Safari private mode): never let it stop the page.
  const store = {
    get(k, area = "localStorage") { try { return window[area].getItem(k); } catch { return null; } },
    set(k, v, area = "localStorage") { try { window[area].setItem(k, v); } catch { /* not saved */ } },
  };
  let MODE = store.get("recon-papers") === "list" ? "list" : "shelf";  // white pages or a list
  const REDUCED = matchMedia("(prefers-reduced-motion: reduce)");
  const HOVER = matchMedia("(hover: hover) and (pointer: fine)");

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
    if (target) return `<button type="button" class="cite" data-target="${esc(target)}" data-cite="${body}" title="Open the cited source">${citeName(body)}</button>`;
    return `<span class="cite">[${body}]</span>`;
  }
  // "[2, 4]" says nothing to a reader, so number citations are shown as authors and year.
  function citeName(body) {
    if (!/^\d{1,2}(\s*,\s*\d{1,2})*$/.test(body)) return body;
    const names = body.match(/\d{1,2}/g).map((n) => {
      const t = CITE.links[n], p = t && t[0] === "P" ? SOURCES[Number(t.slice(1)) - 1] : null;
      const a = p && p.kind === "paper" ? p.authors || [] : [];
      if (!a.length) return null;
      const last = (x) => String(x).trim().split(/\s+/).pop();
      return esc(`${a.length === 2 ? `${last(a[0])} & ${last(a[1])}` : last(a[0]) + (a.length > 2 ? " et al." : "")}, ${yr(p.year)}`);
    });
    return names.every(Boolean) ? names.join("; ") : body;
  }
  // Papers (0-based) a citation's text points to; "[Guo et al., 2024; Shen et al., 2020]" names two.
  function citedPapers(body) {
    const b = esc(body);
    const isIndex = /^\d{1,2}(\s*[,\u2013-]\s*\d{1,2})*$/.test(b);
    const targets = isIndex ? (b.match(/\d{1,2}/g) || []).map((n) => CITE.links[n])
      : Object.entries(CITE.links).filter(([t]) => !/^\d+$/.test(t) && b.includes(t)).map(([, v]) => v);
    return new Set(targets.filter((t) => t && t[0] === "P").map((t) => Number(t.slice(1)) - 1));
  }

  // Once the checks are in, each citation in the answer shows whether the
  // cited paper backs the sentence it stands in. A citation to several papers
  // shows the least favourable result.
  const MARKS = { NOT_SUPPORTED: ["bad", "Not backed"], PARTIAL: ["warn", "Partly backed"], SUPPORTED: ["good", "Backed"] };
  const WORST = Object.keys(MARKS);
  const plain = (s) => String(s || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");
  function markCitations() {
    const rows = RESULT.support || [];
    let marked = 0;
    $("answer").querySelectorAll("button.cite").forEach((btn) => {
      const block = btn.closest("li, p") || $("answer");
      const range = document.createRange();
      range.setStart(block, 0); range.setEndBefore(btn);
      const part = range.cloneContents();
      part.querySelectorAll(".cite").forEach((c) => c.remove());
      const before = plain(part.textContent);
      const papers = citedPapers(btn.dataset.cite);
      let at = -1, hits = [];
      for (const r of rows) {
        if (!papers.has(r.paper)) continue;
        const s = plain(r.match || r.sentence), i = before.lastIndexOf(s.slice(0, 24));
        const n = Math.min(s.length, before.length - i);
        // The text up to the citation must be this sentence, not just start with the same words.
        if (i < 0 || before.length - i > s.length + 4 || before.slice(i, i + n) !== s.slice(0, n)) continue;
        if (i > at) { at = i; hits = []; }
        if (i === at) hits.push(r);
      }
      const worst = WORST.map((v) => hits.find((r) => r.verdict === v)).find(Boolean);
      if (!worst) return;
      const text = MARKS[worst.verdict][1];
      btn.title = `${text}. Open the source to see the passage.`;
      btn.setAttribute("aria-label", `${btn.textContent}. ${text}.`);
      const s = btn.closest(".s");
      if (s) s._rows = [...(s._rows || []), ...hits.filter((r) => MARKS[r.verdict])];
    });
    NOTES = [];
    $("answer").querySelectorAll(".s").forEach((s) => {
      if (!s._rows) return;
      const rows = [...new Set(s._rows)];
      const worst = WORST.map((v) => rows.find((r) => r.verdict === v)).find(Boolean);
      s.classList.add("hl", MARKS[worst.verdict][0]);
      s.style.setProperty("--n", Math.min(marked++, 14));
      s.dataset.note = NOTES.length;
      NOTES.push({ s, rows, worst });
    });
    $("cite-key").classList.toggle("hidden", !marked);
    renderNotes();
  }

  // Wraps each sentence of the answer so it can be highlighted once checked.
  function wrapSentences() {
    $("answer").querySelectorAll("p, li").forEach((block) => {
      let span = null;
      const add = (n) => {
        if (!span) { span = document.createElement("span"); span.className = "s"; block.insertBefore(span, n.parentNode === block ? n : null); }
        span.append(n);
      };
      for (const node of [...block.childNodes]) {
        if (node.nodeType !== 3) { add(node); continue; }
        const parts = node.data.split(/(?<=[.!?])(\s+)(?=["\u201c(]?[A-Z])/);
        if (parts.length === 1) { add(node); continue; }
        parts.forEach((t) => {
          const piece = document.createTextNode(t);
          block.insertBefore(piece, node);
          if (/^\s+$/.test(t)) span = null; else if (t) add(piece);
        });
        node.remove();
      }
    });
  }

  // ---------- margin notes: what each check found, beside its sentence ----------
  let NOTES = [];
  const shortName = (p) => {
    const a = (p.authors || []).map((x) => String(x).trim().split(/\s+/).pop());
    return `${a.length > 2 ? `${a[0]} et al.` : a.join(" & ") || "Unknown author"}, ${yr(p.year)}`;
  };
  function renderNotes() {
    const box = $("notes");
    if (!NOTES.length) {
      box.style.minHeight = "";
      box.innerHTML = RESULT.checks_pending
        ? '<p class="waiting">Checking each cited claim against its paper. The highlights appear when this finishes.</p>' : "";
      return;
    }
    box.innerHTML = NOTES.map(({ rows, worst }, i) => {
      const [cls, name] = MARKS[worst.verdict];
      const same = rows.filter((r) => r.verdict === worst.verdict).length;
      const head = rows.length > 1 && same < rows.length ? `${name} by ${same} of ${rows.length} papers` : name;
      return `<button type="button" class="note ${cls}" data-note="${i}" style="--n:${Math.min(i, 14)}"><b>${head}</b>` +
        `<span>${esc(worst.reason)}</span><span class="who">${esc(shortName(SOURCES[worst.paper] || {}))}</span></button>`;
    }).join("");
    placeNotes();
  }
  // Each note sits level with its sentence, pushed down when the one above needs the room.
  function placeNotes() {
    const box = $("notes"), els = [...box.querySelectorAll(".note")];
    if (!els.length || getComputedStyle(box).display === "none") return;
    const top = box.getBoundingClientRect().top;
    const at = NOTES.map(({ s }) => s.getClientRects()[0].top - top), tall = els.map((e) => e.offsetHeight);
    let y = 0;
    els.forEach((e, i) => { y = Math.max(y, at[i]); e.style.top = `${y}px`; y += tall[i] + 10; });
    box.style.minHeight = `${y}px`;
  }
  function pairNote(i, on) {
    const n = NOTES[i];
    if (!n) return;
    n.s.classList.toggle("on", on);
    $("notes").querySelector(`[data-note="${i}"]`)?.classList.toggle("on", on);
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
    const flush = () => { if (para.length) { out.push(`<p>${inline(para.join(" ").replace(/\n\s*/g, "<br>").replace(/(<br>)+$/, ""))}</p>`); para = []; } };
    for (const raw of esc(text).split("\n")) {
      const line = raw.trim();
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      const li = line.match(/^[-*•]\s+(.*)$/) || line.match(/^\d+\.\s+(.*)$/);
      if (h || !line || line === "---") { flush(); if (list) { out.push("</ul>"); list = false; } }
      if (h) out.push(`<h3>${inline(h[2])}</h3>`);
      else if (li) { flush(); if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inline(li[1])}</li>`); }
      else if (line && line !== "---") { if (list) { out.push("</ul>"); list = false; }
        if (/^\*\*\[/.test(line)) flush();  // each paper of the trust summary starts its own block
        para.push(/ {2}$/.test(raw) ? `${line}\n` : line);  // two trailing spaces are a line break
      }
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
        set("Waking up the free server (up to a minute). The saved example works now.", "");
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
      return `<li class="${cls}"${cls === "run" ? ' aria-current="step"' : ""}>${esc(name)}<span class="ms">${t}</span></li>`;
    }).join("");
    $("step-now").textContent = running ? LABEL[running] || running : "";
  }
  let clockTimer;
  function clock(on) {
    clearInterval(clockTimer);
    if (!on) return;
    const t0 = Date.now(), tick = () => { $("clock").textContent = `${Math.round((Date.now() - t0) / 1000)} s`; };
    tick(); clockTimer = setInterval(tick, 1000);
  }

  // ---------- result ----------
  function render(res) {
    res.web = (res.web || []).map((w) => ({ ...w, url: webUrl(w.url) }));
    RESULT = res;
    const cc = res.citation_check || {};
    CITE = { bad: new Set((cc.ungrounded || []).map((c) => esc(c))), links: {} };
    for (const [k, v] of Object.entries(cc.links || {})) CITE.links[esc(k)] = v;

    SOURCES = [
      ...(res.papers || []).map((p, i) => ({ ...p, kind: "paper", idx: i, rank: i })),
      ...(res.counter_evidence || []).map((p, i) => ({ ...p, kind: "counter", idx: i, rank: i })),
    ];

    document.body.classList.add("answered");
    $("result").classList.remove("hidden");  // shown first so the chart and notes can measure
    renderVerdict(res);
    $("answer").innerHTML = markdown(res.answer || "No answer was generated.");
    wrapSentences();
    markCitations();
    $("asked").textContent = ASKED;
    $("n-papers").textContent = (res.papers || []).length;
    $("n-counter").textContent = (res.counter_evidence || []).length;
    $("n-web").textContent = (res.web || []).length;
    $("n-claims").textContent = (res.claims || []).length;
    $("n-checks").textContent = res.checks_pending ? "…" : (res.support || []).length;
    renderTimeline();
    selectTab("papers");
    renderTrace(res);
  }

  // The paper-text checks arrive after the answer; fill them in where they show.
  function applyChecks(c) {
    if (!RESULT) return;
    Object.assign(RESULT, { support: c.support || [], support_summary: c.support_summary || {},
      trace: c.trace || RESULT.trace, latency_ms: c.latency_ms || RESULT.latency_ms, checks_pending: false });
    const stance = c.stance || {};
    (RESULT.papers || []).forEach((p, i) => { p.stance = stance[String(i)] || null; });
    SOURCES.forEach((s) => { if (s.kind === "paper") s.stance = stance[String(s.idx)] || null; });
    renderVerdict(RESULT);
    $("n-checks").textContent = RESULT.support.length;
    markCitations();
    renderTrace(RESULT);
    if (TAB === "checks") renderList();
    // Only the new blocks of an open paper change, so its scroll position and focus stay put.
    if ($("reader").open) $("r-late").innerHTML = lateBlocks(SOURCES[READER_ORDER[READER_AT]]);
    announce("Claim checks finished.");
  }

  // The stream ended before the checks arrived: say so instead of waiting forever.
  function dropChecks() {
    if (!RESULT || !RESULT.checks_pending) return;
    Object.assign(RESULT, { checks_pending: false, checks_failed: true });
    renderVerdict(RESULT);
    renderNotes();
    $("n-checks").textContent = "0";
  }

  // Tells screen readers about results that appear without a page change.
  function announce(text) { $("live").textContent = text; }

  function lateBlocks(p) { return supportBlock(p) + stanceBlock(p); }

  function renderVerdict(res) {
    const cc = res.citation_check || {};
    const [tone, text, name] = res.answer_failed
      ? ["tone-bad", "The language model could not be reached, so no answer was written. The papers below were still found and scored.", "No answer"]
      : VERDICT[res.verdict] || ["tone-info", ""];
    const papers = res.papers || [];
    const counter = res.counter_evidence || [];
    const ss = res.support_summary || {};
    const judged = ss.checked ? [["good", ss.supported, "backed"], ["warn", ss.partial, "partly backed"], ["bad", ss.not_supported, "not backed"]].filter((x) => x[1]) : [];
    const ledger = res.checks_pending ? '<div class="ledger wait"><p>Checking cited claims against the papers</p><div class="led-bar"><i></i></div></div>'
      : judged.length ? `<div class="ledger"><p>${esc(ss.checked)} claim checks: ${judged.map(([, n, t]) => `${esc(n)} ${t}`).join(", ")}</p>` +
        `<div class="led-bar" aria-hidden="true">${judged.map(([c, n]) => `<i class="${c}" style="flex-grow:${Number(n)}"></i>`).join("")}</div></div>` : "";
    const facts = [
      ...(res.off_topic ? ['<li class="warn">Outside machine learning, so the papers may fit poorly</li>'] : []),
      `<li><b>${papers.length}</b> papers</li>`,
      `<li><b>${counter.length}</b> counter-evidence</li>`,
      cc.total ? `<li><b>${cc.grounded} of ${cc.total}</b> citations match a retrieved paper</li>` : "<li>No citations to check</li>",
      ...(res.checks_failed ? ['<li class="warn">The claim checks did not finish</li>'] : []),
      `<li><b>${esc(res.retries)}</b> extra search${res.retries === 1 ? "" : "es"}</li>`,
      ...(SOURCES.some((p) => p.retracted)
        ? [`<li class="warn"><b>${SOURCES.filter((p) => p.retracted).length}</b> retracted, marked in red</li>`] : []),
      `<li>took <b>${(res.latency_ms / 1000).toFixed(1)} s</b></li>`,
    ];
    $("verdict").innerHTML =
      `<p class="v-text"><b class="${tone}">${esc(name || res.verdict || "Unknown")}.</b> ${esc(text)}</p>` +
      ledger +
      `<ul class="facts">${facts.join("")}</ul>` + (res.critic_notes ? `<p class="critic">On the papers: ${esc(res.critic_notes)}</p>` : "");
  }

  function renderTrace(res) {
    const trace = res.trace || [];
    $("trace").innerHTML = '<tr><th>Step</th><th class="n">Time</th><th class="n">LLM calls</th><th class="n">Tokens in / out</th></tr>' +
      trace.map((t) => `<tr><td>${esc(LABEL[t.node] || t.node)}</td><td class="n">${(t.ms / 1000).toFixed(1)} s</td>` +
        `<td class="n">${esc(t.llm_calls)}</td><td class="n">${esc(t.input_tokens)} / ${esc(t.output_tokens)}</td></tr>`).join("");
  }

  // Papers by year (across) and reliability (up). Counter-evidence is not
  // scored, so it sits in its own lane underneath.
  function renderTimeline() {
    const box = $("timeline");
    const key = (p) => (p.kind === "counter" ? "COUNTER" : p.retracted ? "RETRACTED" : p.label || "NONE");
    const counts = {};
    for (const p of SOURCES) counts[key(p)] = (counts[key(p)] || 0) + 1;
    $("legend").innerHTML = SIGNALS.filter(([k]) => counts[k]).map(([k, name]) =>
      `<span class="s-${k}"><i></i>${esc(name)} ${counts[k]}</span>`).join("") +
      (counts.COUNTER ? `<span class="s-COUNTER"><i></i>Counter-evidence ${counts.COUNTER}</span>` : "");

    const items = SOURCES.filter((p) => Number(p.year) > 1900);
    if (!items.length) { box.style.height = "auto"; box.innerHTML = '<p class="empty">No dated papers.</p>'; return; }
    box.style.height = "";
    const W = box.clientWidth, H = box.clientHeight, left = W > 720 ? 92 : 40, lane = 46, base = 26;
    const years = items.map((p) => Number(p.year));
    let lo = Math.min(...years), hi = Math.max(...years);
    if (hi - lo < 4) { lo -= 2; hi += 2; }
    const x = (y) => left + 24 + ((y - lo) / (hi - lo)) * (W - left - 52);
    const rels = items.filter((p) => p.reliability != null).map((p) => Number(p.reliability));
    const rLo = Math.max(0, Math.floor((Math.min(0.5, ...rels) - 0.05) * 10) / 10), rHi = Math.min(1, Math.ceil((Math.max(0.7, ...rels) + 0.05) * 10) / 10);
    const y = (r) => 16 + (1 - (r - rLo) / (rHi - rLo)) * (H - base - lane - 30);
    const step = Math.max(1, Math.ceil(((hi - lo) * 46) / (W - left)));
    let marks = "";
    for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) marks += `<span class="tick-x" style="left:${x(t)}px">${t}</span>`;
    for (const r of [rLo, (rLo + rHi) / 2, rHi]) marks += `<span class="tick-y" style="top:${y(r)}px"><em>${r.toFixed(2)}</em></span>`;
    if (counts.COUNTER) marks += `<span class="lane" style="bottom:${base}px;height:${lane - 10}px"><em>Not scored</em></span>`;

    const maxCites = Math.max(1, ...items.map((p) => Number(p.citations) || 0));
    const placed = [];
    const dots = items.map((p) => {
      const d = 13 + 17 * (Math.log10(1 + (Number(p.citations) || 0)) / Math.log10(1 + maxCites));
      const cy = p.kind === "counter" || p.reliability == null ? H - base - (lane - 10) / 2 : y(Number(p.reliability));
      let cx = x(Number(p.year));
      // Step aside, left then right, until the dot no longer covers another one.
      for (let k = 1, x0 = cx; k < 24 && placed.some((q2) => Math.hypot(q2.cx - cx, q2.cy - cy) < (q2.d + d) / 2 + 2); k++) {
        cx = Math.min(W - d / 2, Math.max(left + d / 2, x0 + (k % 2 ? -1 : 1) * Math.ceil(k / 2) * 7));
      }
      placed.push({ cx, cy, d });
      const label = p.kind === "counter" ? "Counter-evidence" : tagFor(p);
      const rel = p.reliability != null ? `, reliability ${Number(p.reliability).toFixed(2)}` : "";
      return `<button type="button" class="dot ${signalClass(p)}" data-src="${SOURCES.indexOf(p)}"` +
        ` style="left:${cx.toFixed(1)}px;top:${cy.toFixed(1)}px;width:${d.toFixed(1)}px;height:${d.toFixed(1)}px"` +
        ` title="${esc(p.title)} (${yr(p.year)}), ${esc(label)}${rel}, ${num(p.citations)} citations"` +
        ` aria-label="${esc(p.title)}, ${yr(p.year)}, ${esc(label)}${rel}"></button>`;
    });
    box.innerHTML = marks + dots.join("");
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

  // A paper drawn as a typeset page: venue line, title, authors, abstract.
  function venueLine(p) {
    const src = { semantic_scholar: "Semantic Scholar", openalex: "OpenAlex" }[p.source] || "";
    return [p.venue || src, Number(p.year) > 0 ? p.year : ""].filter(Boolean).join(", ");
  }
  function tagFor(p) {
    if (p.retracted) return "Retracted";
    return p.kind === "counter" ? "Counter-evidence" : SIGNAL_NAME[p.label] || "Unscored";
  }
  function sheet(p, size) {
    const a = p.authors || [];
    const authors = size === "lg" ? a.join(", ") : a.length > 2 ? `${a[0]}, ${a[1]} et al.` : a.join(", ");
    const abs = p.abstract || "";
    const absHtml = abs ? esc(size === "lg" ? abs : abs.slice(0, 900))
      : '<span class="sheet-none">The source returned no abstract for this paper.</span>';
    return `<article class="sheet sheet-${size} ${signalClass(p)}"${size === "lg" ? ' id="r-sheet"' : ' aria-hidden="true"'}>` +
      `<span class="sheet-tag">${esc(tagFor(p))}</span>` +
      `<p class="sheet-run">${esc(venueLine(p))}</p>` +
      `<h2 class="sheet-title"${size === "lg" ? ' id="r-title"' : ""}>${esc(p.title)}</h2>` +
      (authors ? `<p class="sheet-authors">${esc(authors)}</p>` : "") +
      `<p class="sheet-abs-h">Abstract</p><p class="sheet-abs">${absHtml}</p>` +
      (p.doi ? `<p class="sheet-foot">doi:${esc(p.doi)}</p>` : "") +
      "</article>";
  }

  function shelfItem(p, n) {
    const i = SOURCES.indexOf(p);
    const rel = p.reliability != null ? `, reliability ${Number(p.reliability).toFixed(2)}` : "";
    return `<li class="shelf-item" style="--i:${Math.min(n, 12)}">` +
      `<button type="button" class="thumb ${signalClass(p)}" data-src="${i}" aria-label="${esc(p.title)}, ${yr(p.year)}, ${esc(tagFor(p))}">` +
      `${sheet(p, "sm")}</button>` +
      `<span class="shelf-cap ${signalClass(p)}"><span class="lbl">${esc(tagFor(p))}</span>${yr(p.year)}, ${num(p.citations)} cites${rel}</span></li>`;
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
      `<span class="m">${lbl}<span>${who}${yr(p.year)}</span><span>${num(p.citations)} cites</span>${rel}</span></button></li>`;
  }

  // One support check: the answer sentence, the verdict and the closest passage.
  function checkRow(r, inReader = false) {
    const p = SOURCES[r.paper] || {};
    const [cls, name] = SUPPORT[r.verdict] || SUPPORT.UNCHECKED;
    const why = r.verdict === "UNCHECKED" ? "No language model reply, so only the closest passage is shown."
      : r.verdict === "NO_TEXT" ? "The paper has no abstract or open full text to check." : r.reason;
    return `<li class="static chk ${cls}"><span class="vpill">${esc(name)}</span>` +
      `<p class="chk-s">${esc(r.sentence)}</p>` +
      (r.passage ? `<blockquote class="chk-q">${esc(r.passage)}</blockquote>` : "") +
      `<span class="m">${why ? `${esc(why)} ` : ""}From the ${esc(r.source)} of ` +
      (inReader ? "this paper." : `<button type="button" class="linkish" data-src="${r.paper}">${esc(p.title || "the paper")}</button>.`) +
      "</span></li>";
  }

  function renderList() {
    const list = $("list");
    list.className = `list ${TAB}`;
    document.querySelectorAll(".mode").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === MODE)));
    $("list-tools").classList.toggle("hidden", TAB === "claims" || TAB === "web" || TAB === "checks");
    if (TAB === "checks") {
      VIEW = SOURCES.map((p, i) => i).filter((i) => SOURCES[i].kind === "paper");
      list.innerHTML = (RESULT.support || []).map((r) => checkRow(r)).join("") ||
        '<li class="empty">No cited sentences to check.</li>';
      return;
    }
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
    list.className = MODE === "shelf" ? "list shelf" : "list";
    list.innerHTML = rows.map(MODE === "shelf" ? shelfItem : paperRow).join("") ||
      `<li class="empty">${kind === "counter" ? "No counter-evidence was found." : "No papers match this filter."}</li>`;
    // Dim the timeline dots that the label filter hides.
    document.querySelectorAll("#timeline .dot").forEach((d) => {
      d.classList.toggle("dim", !!FILTER && !VIEW.includes(Number(d.dataset.src)));
    });
  }

  function selectTab(tab) {
    TAB = tab;
    FILTER = "";
    document.querySelectorAll(".tab").forEach((t) => {
      const on = t.dataset.tab === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
    });
    $("panel").setAttribute("aria-label", document.querySelector('.tab[aria-selected="true"]').firstChild.data.trim());
    renderFilters(); renderList();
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
      .flatMap((l) => l.replace(/([.!?])\s+(?=[A-Z])/g, "$1\u0000").split("\u0000"));
    const hit = (s) => [...s.matchAll(/\[([^\[\]]{1,120})\]/g)].some((m) =>
      citeTarget(m[1]) === target || keys.some((k) => m[1].includes(k) && !/^\d+$/.test(k)));
    return sentences.filter(hit).slice(0, 4).map((s) => inline(s.replace(/^\s*(?:[-•#]+|\*(?!\*))?\s*/, "")));
  }

  function reference(p) {
    const a = p.authors || [];
    const who = a.length > 2 ? `${a[0]} et al.` : a.join(" and ");
    return `${who ? who + " " : ""}(${yr(p.year)}). ${p.title}.${p.doi ? ` https://doi.org/${p.doi}` : ""}`;
  }

  function openReader(i, order, from) {
    READER_ORDER = order && order.includes(i) ? order : SOURCES.map((_, k) => k);
    READER_AT = READER_ORDER.indexOf(i);
    const dlg = $("reader");
    const show = () => { drawReader(); if (!dlg.open) dlg.showModal(); };
    // Morph the clicked thumbnail into the reader's page where the browser
    // supports view transitions; otherwise the reader slides in.
    if (!from || dlg.open || REDUCED.matches || !document.startViewTransition) { show(); return; }
    from.style.viewTransitionName = "paper";
    dlg.classList.add("vt");
    const t = document.startViewTransition(() => {
      from.style.viewTransitionName = "";
      show();
      $("r-sheet").style.viewTransitionName = "paper";
    });
    t.finished.finally(() => {
      const sh = $("r-sheet");
      if (sh) sh.style.viewTransitionName = "";
    });
  }

  function drawReader() {
    const p = SOURCES[READER_ORDER[READER_AT]];
    const n = READER_ORDER.length;
    $("r-pos").textContent = `${READER_AT + 1} of ${n}`;
    $("r-prev").disabled = READER_AT <= 0;
    $("r-next").disabled = READER_AT >= n - 1;

    const kind = p.kind === "counter"
      ? '<span>Found by the search for critiques and failed replications</span>'
      : `<span>Paper ${p.idx + 1} of ${(RESULT.papers || []).length} retrieved</span>`;
    const rel = p.reliability != null
      ? `<div class="r-score"><span class="big">${Number(p.reliability).toFixed(2)}</span>` +
        `<span class="meter-bar" title="Reliability score from 0 to 1"><span style="width:${Math.round(Math.max(0, Math.min(1, p.reliability)) * 100)}%"></span></span>` +
        `<p class="r-why">${esc(p.reason || "Reliability score from 0 to 1.")}</p></div>`
      : "";
    const source = { semantic_scholar: "Semantic Scholar", openalex: "OpenAlex" }[p.source] || p.source || "";
    const cited = citedIn(p);
    const L = Object.fromEntries(Object.entries(p.links || {}).filter(([, u]) => webUrl(u)));
    const links = [
      L.pdf && `<a class="btn primary" href="${esc(L.pdf)}" ${linkAttrs}>Read PDF</a>`,
      L.doi && `<a class="btn${L.pdf ? "" : " primary"}" href="${esc(L.doi)}" ${linkAttrs}>Publisher page</a>`,
      L.semantic_scholar && `<a class="btn" href="${esc(L.semantic_scholar)}" ${linkAttrs}>Semantic Scholar</a>`,
      L.openalex && `<a class="btn" href="${esc(L.openalex)}" ${linkAttrs}>OpenAlex</a>`,
      !L.pdf && L.scholar && `<a class="btn" href="${esc(L.scholar)}" ${linkAttrs}>Find PDF on Google Scholar</a>`,
      '<button type="button" class="btn" id="r-copy">Copy reference</button>',
    ].filter(Boolean).join("");

    const body = $("r-body");
    body.className = `r-body ${signalClass(p)}`;
    void body.offsetWidth;  // restart the swap animation
    body.classList.add("swap");
    body.innerHTML =
      `<div class="desk">${sheet(p, "lg")}</div><div class="r-side">` +
      `<div class="r-kind">${kind}</div>` +
      `<p class="r-meta">${num(p.citations)} citations${source ? `, found via ${esc(source)}` : ""}${L.pdf ? ", open-access PDF available" : ""}</p>` +
      `<div class="r-links">${links}</div>` +
      rel +
      `<div id="r-late">${lateBlocks(p)}</div>` +
      (cited.length ? `<h3>Cited in the answer</h3><ul class="r-cited">${cited.map((s) => `<li>${s}</li>`).join("")}</ul>` : "") + "</div>";
    body.scrollTop = 0;
    $("r-copy").addEventListener("click", (e) => copyText(reference(p), e.currentTarget, "Copied"));
  }

  function supportBlock(p) {
    if (p.kind !== "paper") return "";
    const rows = (RESULT.support || []).filter((r) => r.paper === p.idx);
    if (!rows.length) return "";
    return `<h3>Does the paper back the answer?</h3><ul class="list r-checks">${rows.map((r) => checkRow(r, true)).join("")}</ul>`;
  }

  function stanceBlock(p) {
    const s = p.stance;
    if (!s || !s.total) return "";
    const pct = (n) => `${(100 * n) / s.total}%`;
    const ex = (s.examples || []).map((e) =>
      `<li class="st-${e.stance}"><span class="vpill">${e.stance === "contrasting" ? "Contrasting" : "Supporting"}</span>` +
      `<p>${esc(e.text)}</p><span class="m">${esc(e.title)} (${yr(e.year)})</span></li>`).join("");
    return `<h3>How later papers cite it</h3>` +
      `<div class="stance" role="img" aria-label="${s.supporting} supporting, ${s.contrasting} contrasting, ${s.mentioning} mentioning">` +
      `<span class="st-s" style="width:${pct(s.supporting)}"></span><span class="st-c" style="width:${pct(s.contrasting)}"></span>` +
      `<span class="st-m" style="width:${pct(s.mentioning)}"></span></div>` +
      `<p class="stance-key"><span class="st-s">${s.supporting} supporting</span><span class="st-c">${s.contrasting} contrasting</span>` +
      `<span class="st-m">${s.mentioning} mentioning</span></p>` +
      `<p class="m stance-note">From ${s.total} citing sentences in Semantic Scholar, sorted by ` +
      `${s.method === "keyword" ? "phrases such as \u201cfailed to replicate\u201d (not confirmed by the language model)" : "the language model, after a phrase filter"}.</p>` +
      (ex ? `<ul class="r-stance">${ex}</ul>` : "");
  }

  function stepReader(d) {
    const next = READER_AT + d;
    if (next < 0 || next >= READER_ORDER.length) return;
    READER_AT = next;
    drawReader();
    const other = d > 0 ? $("r-prev") : $("r-next");
    if ((d > 0 ? $("r-next") : $("r-prev")).disabled && document.activeElement !== other
        && (document.activeElement === document.body || document.activeElement?.disabled)) other.focus();
  }

  // ---------- citation preview on hover (mouse only) ----------
  let peekTimer;
  function showPeek(btn) {
    const t = btn.dataset.target || "";
    const p = t[0] === "P" ? SOURCES[Number(t.slice(1)) - 1] : null;
    if (!p || p.kind !== "paper") return;
    const peek = $("peek");
    peek.innerHTML = sheet(p, "md");
    peek.hidden = false;
    const r = btn.getBoundingClientRect(), w = peek.offsetWidth, h = peek.offsetHeight;
    const left = Math.min(Math.max(12, r.left + r.width / 2 - w / 2), innerWidth - w - 12);
    const top = Math.max(8, Math.min(r.top - h - 12 > 8 ? r.top - h - 12 : r.bottom + 12, innerHeight - h - 8));
    peek.style.left = `${left}px`; peek.style.top = `${top}px`;
    requestAnimationFrame(() => peek.classList.add("on"));
  }
  function hidePeek() {
    clearTimeout(peekTimer);
    const peek = $("peek");
    peek.classList.toggle("on", false);
    peek.hidden = true;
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
    const checks = (r.support || []).filter((c) => SUPPORT[c.verdict]).map((c) =>
      `- ${SUPPORT[c.verdict][1]}: ${c.sentence} (paper ${c.paper + 1}, ${c.source})`).join("\n");
    return `# ${ASKED}\n\nVerdict: ${r.verdict}\n\n${r.answer}\n\n## Papers\n${refs}\n` +
      (checks ? `\n## Support check\n${checks}\n` : "");
  }

  // ---------- run ----------
  const IDLE_MS = 240000;  // give up if the stream sends nothing for 4 minutes
  async function run(question, decay) {
    hidePeek();
    $("error").classList.add("hidden");
    $("result").classList.add("hidden");
    $("progress").classList.remove("hidden");
    document.body.classList.add("asked");
    document.body.classList.toggle("answered", false);
    scrollTo({ top: 0, behavior: "instant" });
    clock(true);
    const done = [];
    showSteps(done, "planner");
    const r = await fetch(`${API}/research/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, decay, session_id: store.get("recon-session", "sessionStorage") || null }),
    });
    if (!r.ok) {
      let detail = `Request failed (${r.status}).`;
      try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : detail; } catch { /* not JSON */ }
      throw new Error(detail);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "", got = false, idle;
    const stalled = new Promise((_, no) => { idle = () => { clearTimeout(idle.t); idle.t = setTimeout(() => no(new Error("The server stopped responding. Try again.")), IDLE_MS); }; });
    stalled.catch(() => {});
    try {
    for (;;) {
      idle();
      const { value, done: end } = await Promise.race([reader.read(), stalled]);
      if (end) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = (block.match(/^event: (.*)$/m) || [])[1];
        const data = (block.match(/^data: (.*)$/m) || [])[1];
        if (!ev || !data) continue;
        let payload;
        try { payload = JSON.parse(data); } catch { throw new Error("The server sent a reply the page could not read. Try again."); }
        if (ev === "step") {
          if (payload.node !== "session_loader") done.push(payload);
          showSteps(done, payload.next);
        } else if (ev === "result") {
          got = true;
          clock(false);
          $("progress").classList.add("hidden");  // step times stay in Run details
          if (payload.session_id) store.set("recon-session", payload.session_id, "sessionStorage");
          render(payload);
          scrollTo({ top: 0, behavior: "instant" });
          announce(payload.answer_failed ? "No answer could be written." : `Answer ready. Verdict: ${payload.verdict}.`);
        } else if (ev === "checks") {
          applyChecks(payload);
        } else if (ev === "error") {
          throw new Error(payload.detail || "The pipeline failed.");
        }
      }
    }
    if (!got) throw new Error("The connection closed before a result arrived. Try again.");
    } catch (err) {
      if (!got) throw err;  // with the answer on screen, only the checks were lost
    } finally {
      dropChecks();
      clearTimeout(idle.t);
      reader.cancel().catch(() => {});
    }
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
  // A saved real run, bundled with the page, so a first visit shows a full
  // result at once even while a sleeping free server is still waking up.
  $("demo").addEventListener("click", async () => {
    const btn = $("demo");
    btn.disabled = true;
    try {
      const r = await fetch("static/example.json");
      if (!r.ok) throw new Error(String(r.status));
      const ex = await r.json();
      if (go.disabled) return;  // a live run started meanwhile
      $("error").classList.add("hidden");
      $("progress").classList.add("hidden");
      document.body.classList.add("asked");
      ASKED = ex.question || "";
      render(ex.result);
      const note = $("example-note");
      note.textContent = `Saved run of "${ex.question}" from ${ex.date}, shown as it was returned. ` +
        "Ask your own question above for a live run.";
      note.classList.remove("hidden");
      scrollTo({ top: 0, behavior: "instant" });
      placeNotes();
      $("asked").focus({ preventScroll: true });
    } catch {
      $("error").textContent = "The saved example could not be loaded.";
      $("error").classList.remove("hidden");
    } finally { btn.disabled = go.disabled; }
  });

  $("ask").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("example-note").classList.add("hidden");
    const question = q.value.trim();
    if (!question || go.disabled) return;
    ASKED = question;
    go.disabled = $("demo").disabled = true; go.classList.add("busy"); go.querySelector(".go-label").textContent = "Researching";
    try { await run(question, $("decay").value); }
    catch (err) {
      clock(false);
      $("progress").classList.add("hidden");
      document.body.classList.toggle("asked", false);
      document.body.classList.toggle("answered", false);
      $("error").textContent = err.message || String(err);
      $("error").classList.remove("hidden");
    }
    finally { health(); go.disabled = $("demo").disabled = false; go.classList.toggle("busy", false); go.querySelector(".go-label").textContent = "Research"; }
  });

  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => selectTab(t.dataset.tab)));
  document.querySelector(".tabs").addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const tabs = [...document.querySelectorAll(".tab")];
    const at = tabs.findIndex((t) => t.dataset.tab === TAB);
    const next = tabs[(at + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    selectTab(next.dataset.tab);
    next.focus();
  });
  $("filters").addEventListener("click", (e) => {
    const b = e.target.closest("[data-filter]");
    if (!b) return;
    FILTER = b.dataset.filter; renderFilters(); renderList();
    $("filters").querySelector('[aria-pressed="true"]')?.focus();  // the chips were rebuilt
  });
  $("sort").addEventListener("change", (e) => { SORT = e.target.value; renderList(); });
  $("list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-src]");
    if (b) openReader(Number(b.dataset.src), VIEW, b.classList.contains("thumb") ? b : null);
  });
  document.querySelectorAll(".mode").forEach((b) => b.addEventListener("click", () => {
    MODE = b.dataset.mode;
    store.set("recon-papers", MODE);
    renderList();
  }));
  $("answer").addEventListener("pointerover", (e) => {
    const b = e.target.closest("button.cite");
    if (!b || !HOVER.matches) return;
    clearTimeout(peekTimer);
    peekTimer = setTimeout(() => showPeek(b), 220);
  });
  $("answer").addEventListener("pointerout", (e) => {
    if (e.target.closest("button.cite")) hidePeek();
  });
  // Pointing at a sentence or its note picks out the other one.
  for (const id of ["answer", "notes"]) {
    for (const [type, on] of [["pointerover", true], ["pointerout", false], ["focusin", true], ["focusout", false]]) {
      $(id).addEventListener(type, (e) => { const el = e.target.closest("[data-note]"); if (el) pairNote(Number(el.dataset.note), on); });
    }
  }
  const openNote = (i) => {
    if (!NOTES[i]) return;
    openReader(NOTES[i].worst.paper, SOURCES.map((_, k) => k).filter((k) => SOURCES[k].kind === "paper"));
    if (innerWidth <= 760) $("r-late").scrollIntoView();  // one column: go to the check, past the abstract
  };
  $("notes").addEventListener("click", (e) => {
    const n = e.target.closest("[data-note]");
    if (n) openNote(Number(n.dataset.note));
  });
  window.addEventListener("scroll", hidePeek, { passive: true });
  $("timeline").addEventListener("click", (e) => {
    const b = e.target.closest("[data-src]");
    if (!b) return;
    const order = SOURCES.map((_, k) => k).filter((k) => Number(SOURCES[k].year) > 1900)
      .sort((a, c) => SOURCES[a].year - SOURCES[c].year);
    openReader(Number(b.dataset.src), order);
  });
  $("answer").addEventListener("click", (e) => {
    const b = e.target.closest("button.cite");
    const own = e.target.closest(".note"), s = e.target.closest(".s[data-note]");
    if (own) { openNote(Number(own.dataset.note)); return; }
    if (!b && s && getComputedStyle($("notes")).display === "none") {
      // No margin on small screens, so the note opens under its sentence's paragraph.
      const block = s.closest("p, li"), old = block.querySelector(".note"), same = old && old.dataset.note === s.dataset.note;
      if (old) old.remove();
      if (!same) block.append($("notes").querySelector(`[data-note="${s.dataset.note}"]`).cloneNode(true));
      return;
    }
    if (!b) return;
    hidePeek();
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
    dlg.classList.toggle("vt", false);  // the morph is over; let the close animation run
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
    resizeTimer = setTimeout(() => { if (RESULT) { renderTimeline(); placeNotes(); } }, 150);
  });
  document.fonts?.ready.then(() => { if (NOTES.length) placeNotes(); });
  health();
})();
