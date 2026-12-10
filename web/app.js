// RECON v2 front end. Plain JavaScript, no build step.
// The page is served by the API itself; to host the page elsewhere (for
// example GitHub Pages) set window.RECON_API to the API's base URL.
(() => {
  "use strict";
  const API = (window.RECON_API || "").replace(/\/$/, "");
  const $ = (id) => document.getElementById(id);
  const STEPS = [
    ["planner", "Planning sub-questions"],
    ["retriever", "Searching papers and the web"],
    ["counter_evidence", "Looking for counter-evidence"],
    ["critic", "Scoring reliability"],
    ["retry_retriever", "Searching again with rewritten questions"],
    ["synthesizer", "Writing the cited answer"],
  ];
  const LABEL = Object.fromEntries(STEPS);
  const VERDICT = {
    PASS: ["tone-good", "The evidence looks current and consistent."],
    FORCED_PASS: ["tone-warn", "Answered after the maximum number of searches; evidence may be thin."],
    STALE: ["tone-warn", "Much of the evidence is old or losing support."],
    CONTRADICTED: ["tone-bad", "Retrieved papers disagree with each other."],
    INSUFFICIENT: ["tone-warn", "Too few relevant papers were found."],
  };
  const SIGNAL_TONE = { FOUNDATIONAL: "tone-good", CURRENT: "tone-good", DECLINING: "tone-warn", SUPERSEDED: "tone-bad" };

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Minimal Markdown: headings, bullet lists, bold, italics, paragraphs and
  // citation highlighting. Everything is escaped first, so model output can
  // never inject HTML.
  let UNGROUNDED = new Set();
  function citeSpan(_, body) {
    const bad = body.split(/;\s*/).some((c) => UNGROUNDED.has(c.trim()));
    return bad ? `<span class="cite bad" title="Does not match any retrieved paper">[${body}]</span>`
               : `<span class="cite">[${body}]</span>`;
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
      const li = line.match(/^[-*]\s+(.*)$/) || line.match(/^\d+\.\s+(.*)$/);
      if (h || !line || line === "---") { flush(); if (list) { out.push("</ul>"); list = false; } }
      if (h) out.push(`<h3>${inline(h[2])}</h3>`);
      else if (li) { flush(); if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inline(li[1])}</li>`); }
      else if (line && line !== "---") { if (list) { out.push("</ul>"); list = false; } para.push(line); }
    }
    flush();
    if (list) out.push("</ul>");
    return out.join("");
  }

  // --- server status ---
  // A free host puts the server to sleep when idle; the first request wakes
  // it, which can take a minute. Keep checking for a while before giving up.
  async function health(attempt = 0) {
    const el = $("status");
    try {
      const r = await fetch(`${API}/health`);
      if (!r.ok) throw new Error(String(r.status));
      const h = await r.json();
      if (!h.llm_configured) { el.textContent = "Language model not configured"; el.className = "status bad"; }
      else if (h.daily_remaining === 0) { el.textContent = "Daily demo limit reached. Try again tomorrow."; el.className = "status bad"; }
      else { el.textContent = `Ready: ${h.model || h.provider}`; el.className = "status ok"; }
    } catch {
      if (attempt < 9) {
        el.textContent = "Waking up the server. This can take up to a minute."; el.className = "status";
        setTimeout(() => health(attempt + 1), 10000);
      } else {
        el.textContent = "Server not reachable. Try reloading the page later."; el.className = "status bad";
      }
    }
  }

  // --- progress ---
  function showSteps(done, running) {
    $("steps").innerHTML = done.map((d) =>
      `<li class="done">${esc(LABEL[d.node] || d.node)}<span class="ms muted">${d.ms != null ? (d.ms / 1000).toFixed(1) + " s" : ""}</span></li>`
    ).join("") + (running ? `<li class="run">${esc(running)}</li>` : "");
  }

  // --- result ---
  function render(res) {
    const [tone, text] = VERDICT[res.verdict] || ["tone-info", ""];
    const cc = res.citation_check || {};
    const cites = cc.total ? `${cc.grounded} of ${cc.total} citations match retrieved papers.` : "No citations to check.";
    $("verdict").innerHTML =
      `<span class="badge ${tone}">${esc(res.verdict || "UNKNOWN")}</span>` +
      `<p class="notes">${esc(text)} ${esc(res.critic_notes || "")}</p>` +
      `<p class="meta muted">${esc(cites)} Searches retried: ${esc(res.retries)}. Time: ${(res.latency_ms / 1000).toFixed(1)} s.</p>`;
    UNGROUNDED = new Set((cc.ungrounded || []).map((c) => esc(c)));
    $("answer").innerHTML = markdown(res.answer || "No answer was generated.");

    const papers = res.papers || [];
    $("paper-count").textContent = `(${papers.length})`;
    $("papers").innerHTML = papers.map((p) => {
      const link = p.doi ? `https://doi.org/${encodeURIComponent(p.doi).replace(/%2F/g, "/")}` : "";
      const title = link ? `<a href="${esc(link)}" target="_blank" rel="noopener">${esc(p.title)}</a>` : esc(p.title);
      const lbl = p.label ? `<span class="lbl ${SIGNAL_TONE[p.label] || "tone-info"}">${esc(p.label)}</span>` : "";
      const rel = p.reliability != null ? ` · reliability ${Number(p.reliability).toFixed(2)}` : "";
      return `<li class="l-${esc(p.label || "none")}"><div class="t">${title}</div>` +
        `<div class="m">${lbl}${esc(p.year)} · ${Number(p.citations || 0).toLocaleString("en-US")} citations${rel}</div>` +
        (p.reason ? `<div class="m">${esc(p.reason)}</div>` : "") + "</li>";
    }).join("") || '<li class="muted">No papers.</li>';

    const claims = res.claims || [];
    $("claims").innerHTML = claims.map((c) =>
      `<li>${esc(c.text)}<div class="m">${esc(c.confidence)} confidence · ${esc(c.source_title)} (${esc(c.source_year)})</div></li>`
    ).join("") || '<li class="muted">No claims extracted.</li>';

    const trace = res.trace || [];
    $("trace").innerHTML = '<tr><th>Step</th><th class="n">Time</th><th class="n">LLM calls</th><th class="n">Tokens in / out</th></tr>' +
      trace.map((t) => `<tr><td>${esc(LABEL[t.node] || t.node)}</td><td class="n">${(t.ms / 1000).toFixed(1)} s</td>` +
        `<td class="n">${esc(t.llm_calls)}</td><td class="n">${esc(t.input_tokens)} / ${esc(t.output_tokens)}</td></tr>`).join("");
    $("result").classList.remove("hidden");
  }

  function fail(msg) {
    const el = $("error");
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  // --- run ---
  async function run(question, decay) {
    $("error").classList.add("hidden");
    $("result").classList.add("hidden");
    $("progress").classList.remove("hidden");
    const done = [];
    showSteps(done, LABEL.planner);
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
          showSteps(done, payload.next && LABEL[payload.next]);
        } else if (ev === "result") {
          got = true;
          showSteps(done, null);
          if (payload.session_id) sessionStorage.setItem("recon-session", payload.session_id);
          render(payload);
        } else if (ev === "error") {
          throw new Error(payload.detail || "The pipeline failed.");
        }
      }
    }
    if (!got) throw new Error("The connection closed before a result arrived. Try again.");
  }

  // --- wiring ---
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
    go.disabled = true; go.textContent = "Researching...";
    try { await run(question, $("decay").value); }
    catch (err) { $("progress").classList.add("hidden"); fail(err.message || String(err)); }
    finally { go.disabled = false; go.textContent = "Research"; }
  });
  health();
})();
