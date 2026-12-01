/* Perceptron frontend. Everything shown comes from the local API (SQLite, files, live model calls). */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 1) => (v === null || v === undefined ? "n/a" : `${(100 * v).toFixed(d)}%`);
const num = (v, d = 3) => (v === null || v === undefined ? "n/a" : Number(v).toFixed(d));
const time = (ts) => (ts ? new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "");
const date = (ts) => (ts ? new Date(ts).toLocaleString([], { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }) : "");
const store = { get: (k, d) => { try { return localStorage.getItem(k) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };

async function api(path, options = {}) {
  const init = { headers: { "Content-Type": "application/json" }, ...options };
  if (init.body && typeof init.body !== "string") init.body = JSON.stringify(init.body);
  const response = await fetch(path, init);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `${response.status} ${response.statusText}`);
  return data;
}

function toast(message, error = false) {
  const t = $("#toast");
  t.textContent = message; t.className = `toast${error ? " err" : ""}`; t.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), error ? 7000 : 3500);
}

const S = {
  overview: null, domain: store.get("perceptron.domain", "idd"), images: [], image: null, cls: "",
  graph: null, run: null, lastEvent: 0, nodeState: {}, traversed: new Set(), lastStarted: null, payloads: {},
  epochs: [], selectedNode: null, follow: true, pollTimer: null, cases: null,
};
const domainOf = (k = S.domain) => S.overview?.domains.find((d) => d.key === k);
const condLabel = (name, k = S.domain) => domainOf(k)?.conditions.find((c) => c.name === name)?.label || name || "clean";

/* ------------------------------------------------------------------ image frame with boxes */
function frame(url, { gt = [], objects = null, preds = [], hl = "", caption = "", cls = "" } = {}) {
  const status = (i) => objects?.find((o) => o.gt_index === i)?.status;
  const fade = (name) => (hl && name !== hl ? ' opacity=".28"' : "");
  const g = gt.map((o, i) => {
    const s = status(i); const [x1, y1, x2, y2] = o.bbox_xyxy;
    const k = s === undefined ? "plain" : s === "correct" ? "correct" : "failed";
    return `<rect class="box-gt ${k}" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"${fade(o.class_name)}><title>${esc(o.class_name)}: ${esc(s || "ground truth")}</title></rect>`;
  }).join("");
  const p = preds.map((d) => {
    const [x1, y1, x2, y2] = d.bbox_xyxy;
    return `<g${fade(d.class_name)}><rect class="box-pred" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"/><text class="box-label" x="${x1 + 2}" y="${Math.max(11, y1 - 3)}" stroke="#ffd400" stroke-width="3">${esc(d.class_name)} ${d.confidence.toFixed(2)}</text><text class="box-label" x="${x1 + 2}" y="${Math.max(11, y1 - 3)}">${esc(d.class_name)} ${d.confidence.toFixed(2)}</text></g>`;
  }).join("");
  return `<figure class="frame ${cls}"><img src="${esc(url)}" alt="${esc(caption || "image")}" loading="lazy"><svg viewBox="0 0 640 640" preserveAspectRatio="none">${g}${p}</svg>${caption ? `<figcaption>${esc(caption)}</figcaption>` : ""}</figure>`;
}
document.addEventListener("load", (e) => {
  if (e.target.tagName === "IMG" && e.target.parentElement?.classList.contains("frame")) {
    const svg = e.target.parentElement.querySelector("svg");
    if (svg) svg.setAttribute("viewBox", `0 0 ${e.target.naturalWidth} ${e.target.naturalHeight}`);
  }
}, true);
const legend = (dark = false) => `<div class="legend"><span><i style="border-color:var(--after)"></i>ground truth, predicted correctly</span><span><i style="border-color:var(--before);border-top-style:dashed"></i>ground truth, failed</span><span><i style="border-color:#ffd400"></i>model prediction</span></div>`;
const objChips = (objects, hl) => `<div class="objlist">${objects.map((o) => `<span class="obj ${o.status === "correct" ? "" : "f"} ${o.class_name === hl ? "hl" : ""}">${esc(o.class_name)} · ${esc(o.status.replace(/_/g, " "))}</span>`).join("")}</div>`;

/* ------------------------------------------------------------------ routing */
function route() {
  const tab = (location.hash || "#lab").slice(1).split("/")[0];
  const view = ["lab", "history", "cases", "sim"].includes(tab) ? tab : "lab";
  $$(".view").forEach((v) => (v.hidden = v.dataset.view !== view));
  $$(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.tab === view));
  if (view === "history") renderHistory();
  if (view === "cases") renderCases();
  if (view === "sim") renderSim();
  const step = +(location.hash.split("/")[1] || NaN);
  if (view === "lab" && step >= 0 && step <= 3) requestAnimationFrame(() => goTo(step, true));
  observeReveal();
}
window.addEventListener("hashchange", route);

function observeReveal() {
  const io = new IntersectionObserver((entries) => entries.forEach((e) => e.isIntersecting && e.target.classList.add("in")), { threshold: 0.12 });
  $$(".reveal:not(.in)").forEach((el) => io.observe(el));
}

function renderNavStatus() {
  const parts = S.overview.domains.filter((d) => d.available).map((d) => `<span>${esc(d.title)} · <b>${esc(d.current_model)}</b></span>`);
  const active = S.overview.active[0];
  if (active) parts.unshift(`<span><span class="pulse"></span>${active.status === "awaiting_approval" ? "awaiting approval" : "agent running"}</span>`);
  $("#nav-status").innerHTML = parts.join("");
}

/* ------------------------------------------------------------------ Test Lab: horizontal track */
const STEP_NAMES = ["Choose", "Single pass", "Agent", "Improvement"];
function setupTrack() {
  const track = $("#track");
  $("#steps").innerHTML = STEP_NAMES.map((n, i) => `<button data-goto="${i}"><b>0${i + 1}</b>${n}</button>`).join("");
  document.addEventListener("click", (e) => { const b = e.target.closest("[data-goto]"); if (b) goTo(+b.dataset.goto); });
  const sync = () => {
    const i = Math.round(track.scrollLeft / track.clientWidth);
    $$("#steps button").forEach((b, j) => b.classList.toggle("active", i === j));
    $$(".panel")[i]?.querySelectorAll(".reveal").forEach((el) => el.classList.add("in"));
  };
  track.addEventListener("scroll", () => requestAnimationFrame(sync), { passive: true });
  let lock = false;
  track.addEventListener("wheel", (e) => {
    if (window.innerWidth <= 900 || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    let el = e.target;
    while (el && el !== track) {
      if (el.scrollHeight > el.clientHeight + 2 && /(auto|scroll)/.test(getComputedStyle(el).overflowY)) {
        const atTop = el.scrollTop <= 0, atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 2;
        if ((e.deltaY < 0 && !atTop) || (e.deltaY > 0 && !atBottom)) return; // let the panel scroll first
      }
      if (el.classList?.contains("filmstrip") || el.classList?.contains("strip") || el.classList?.contains("pipeline-wrap")) return;
      el = el.parentElement;
    }
    e.preventDefault();
    if (lock || Math.abs(e.deltaY) < 8) return;
    lock = true; setTimeout(() => (lock = false), 800);
    const i = Math.round(track.scrollLeft / track.clientWidth);
    goTo(Math.max(0, Math.min(3, i + (e.deltaY > 0 ? 1 : -1))));
  }, { passive: false });
  document.addEventListener("keydown", (e) => {
    if ($("#view-lab").hidden || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    const i = Math.round(track.scrollLeft / track.clientWidth);
    if (e.key === "ArrowRight") goTo(Math.min(3, i + 1));
    if (e.key === "ArrowLeft") goTo(Math.max(0, i - 1));
  });
  sync();
}
function goTo(i, instant = false) {
  if (location.hash && !location.hash.startsWith("#lab")) location.hash = "#lab";
  const track = $("#track"), behavior = instant ? "instant" : "smooth";
  if (window.innerWidth <= 900) $$(".panel")[i].scrollIntoView({ behavior });
  else track.scrollTo({ left: i * track.clientWidth, behavior });
}

/* ------------------------------------------------------------------ 01 choose */
function renderDomains() {
  $("#domain-switch").innerHTML = S.overview.domains.map((d) => `<button role="radio" data-domain="${d.key}" ${d.available ? "" : "disabled"} title="${esc(d.reason)}"><span class="t">${esc(d.title)}</span><span class="s">${esc(d.subtitle)}</span></button>`).join("");
  $$("#domain-switch button").forEach((b) => b.addEventListener("click", () => selectDomain(b.dataset.domain)));
}

async function selectDomain(key) {
  if (!domainOf(key)?.available) key = S.overview.domains.find((d) => d.available)?.key;
  S.domain = key; store.set("perceptron.domain", key);
  const d = domainOf();
  $$("#domain-switch button").forEach((b) => { b.classList.toggle("active", b.dataset.domain === key); b.setAttribute("aria-checked", b.dataset.domain === key); });
  $("#domain-caveat").hidden = !d.caveat; $("#domain-caveat").textContent = d.caveat;
  $("#class-filter").innerHTML = `<option value="">Any ${esc(d.object_word)} class</option>` + d.classes.map((c) => `<option>${esc(c)}</option>`).join("");
  S.cls = "";
  $("#sp-model").innerHTML = d.models.map((m) => `<option value="${esc(m.version)}">${esc(m.version)}${m.status === "base" ? " — original (before learning)" : m.is_current ? " — current" : ` — ${m.status}`}</option>`).join("");
  $("#sp-condition").innerHTML = `<option value="">None (original image only)</option>` + d.conditions.map((c) => `<option value="${c.name}">${esc(c.label)}${c.trainable ? "" : " (test only)"}</option>`).join("");
  $("#sp-results").innerHTML = `<p class="empty">Choose an image, set a condition and run a prediction.</p>`;
  $("#pool-note").textContent = `${d.pool.probe} images available · ${d.pool.heldout} held out for evaluation (never shown, never trained on)`;
  await loadImages();
  await attachLatestRun();
}

async function loadImages() {
  const q = new URLSearchParams({ domain: S.domain, ...(S.cls ? { class: S.cls } : {}) });
  S.images = (await api(`/api/images?${q}`)).images;
  const preferred = store.get(`perceptron.image.${S.domain}`);
  const keep = S.images.find((i) => i.path === (S.image?.path || preferred)) || S.images[0];
  $("#image-select").innerHTML = S.images.map((i) => `<option value="${esc(i.path)}">${esc(i.name)} — ${i.objects} ${esc(domainOf().object_word)}s${i.captured ? ` · ${esc(i.captured)}` : ""}</option>`).join("");
  $("#filmstrip").innerHTML = S.images.slice(0, 120).map((i) => `<button class="thumb" data-path="${esc(i.path)}" title="${esc(i.name)}"><div class="ti"><img src="${esc(i.url)}" alt="" loading="lazy"></div><div class="tl">${esc(i.name)}</div></button>`).join("");
  $$("#filmstrip .thumb").forEach((b) => b.addEventListener("click", () => chooseImage(b.dataset.path)));
  if (keep) chooseImage(keep.path); else { $("#chosen-frame").innerHTML = ""; $("#chosen-meta").innerHTML = `<p class="empty">No image contains this class.</p>`; }
}

async function chooseImage(path) {
  S.image = S.images.find((i) => i.path === path); if (!S.image) return;
  store.set(`perceptron.image.${S.domain}`, path);
  $("#image-select").value = path;
  $$("#filmstrip .thumb").forEach((b) => b.classList.toggle("active", b.dataset.path === path));
  $("#filmstrip .thumb.active")?.scrollIntoView({ inline: "nearest", block: "nearest", behavior: "smooth" });
  const { ground_truth } = await api(`/api/annotations?${new URLSearchParams({ domain: S.domain, image: path })}`);
  $("#chosen-frame").outerHTML = frame(S.image.url, { gt: ground_truth, hl: S.cls }).replace("<figure ", '<figure id="chosen-frame" ');
  const d = domainOf();
  $("#chosen-meta").innerHTML = `<p class="eyebrow">Selected image</p><h3>${esc(S.image.name)}</h3>
    <p class="muted">${S.image.objects} annotated ${esc(d.object_word)}s${S.image.captured ? ` · captured in ${esc(S.image.captured)}` : ""} · ${esc(d.subtitle)}</p>
    <div class="chips">${Object.entries(S.image.classes).map(([k, v]) => `<span class="chip ${k === S.cls ? "hl" : ""}">${v} × ${esc(k)}</span>`).join("")}</div>
    <div class="legend"><span><i style="border-color:#fff;border-top-style:dashed"></i>human annotation (ground truth)</span></div>
    <p class="muted small" style="margin-top:18px">Next: run a single prediction on it, then hand it to the agent.</p>`;
  $("#agent-image").innerHTML = `<img src="${esc(S.image.url)}" alt="">`;
}

/* ------------------------------------------------------------------ 02 single pass */
async function runSinglePass() {
  if (!S.image) return toast("Choose an image first", true);
  const button = $("#sp-run"); button.disabled = true; button.textContent = "Running…";
  try {
    const body = { domain: S.domain, image: S.image.path, model: $("#sp-model").value, condition: $("#sp-condition").value || null,
      severity: +$("#sp-severity").value, seed: +$("#sp-seed").value, conf: +$("#sp-conf").value };
    const r = await api("/api/predict", { method: "POST", body });
    const cols = [["Original", r.original, null], ...(r.stressed ? [[`${condLabel(r.stressed.condition)} · severity ${r.stressed.severity.toFixed(2)}`, r.stressed, r.stressed]] : [])];
    const isBase = domainOf().models.find((m) => m.version === r.model)?.status === "base";
    $("#sp-results").innerHTML = `<p class="eyebrow">${isBase ? "Before closed-loop learning" : "Model"} · ${esc(r.model)} · confidence ≥ ${r.conf}</p>
      <div class="sp-grid">${cols.map(([title, res, st]) => `<div class="sp-col">
        <h4><span>${esc(title)}</span><span class="muted">${res.predictions.length} predictions</span></h4>
        ${frame(res.url, { gt: r.ground_truth, objects: res.objects, preds: res.predictions, hl: S.cls })}
        ${st?.label_ambiguity_flag ? `<p class="muted small">The generator flags some annotations as possibly invisible at this severity.</p>` : ""}
        <div class="metrics">${[["Correct", res.metrics.tp], ["Missed / wrong", res.metrics.fn], ["False pos.", res.metrics.fp], ["Precision", pct(res.metrics.precision, 0)], ["Recall", pct(res.metrics.recall, 0)], ["F1", num(res.metrics.f1, 2)]].map(([k, v]) => `<div class="metric"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("")}</div>
        ${objChips(res.objects, S.cls)}</div>`).join("")}</div>${legend()}
      <p class="muted small">A ground-truth ${esc(domainOf().object_word)} counts as correct when a prediction matches it with IoU ≥ 0.5 and the right class.</p>`;
  } catch (err) { toast(err.message, true); } finally { button.disabled = false; button.textContent = "Run prediction"; }
}

/* ------------------------------------------------------------------ 03 agent: pipeline */
const NODE_W = 150, NODE_H = 58, GAP_X = 24, PER_ROW = 8, ROW_Y = [26, 176];
function nodePos(i) {
  const row = Math.floor(i / PER_ROW), col = i % PER_ROW, c = row % 2 ? PER_ROW - 1 - col : col;
  return { x: 12 + c * (NODE_W + GAP_X), y: ROW_Y[row] };
}
function drawPipeline() {
  const order = S.overview.stages.map((s) => s.id);
  const idx = Object.fromEntries(order.map((id, i) => [id, i]));
  const W = 24 + PER_ROW * (NODE_W + GAP_X), H = 260;
  const svg = $("#pipeline"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const edges = S.graph.edges.map((e) => {
    const a = nodePos(idx[e.source]), b = nodePos(idx[e.target]);
    const seq = idx[e.target] === idx[e.source] + 1;
    let d;
    if (seq && a.y === b.y) { const left = a.x < b.x; d = `M${left ? a.x + NODE_W : a.x} ${a.y + NODE_H / 2} L${left ? b.x : b.x + NODE_W} ${b.y + NODE_H / 2}`; }
    else if (seq) d = `M${a.x + NODE_W / 2} ${a.y + NODE_H} L${b.x + NODE_W / 2} ${b.y}`;
    else { const mx = (a.x + b.x) / 2 + NODE_W / 2; d = `M${a.x + NODE_W / 2} ${a.y + NODE_H} Q${mx} ${H - 4} ${b.x + NODE_W / 2} ${b.y + NODE_H}`; }
    return `<path class="edge ${seq ? "" : "cond"}" data-edge="${e.source}>${e.target}" d="${d}" ${seq ? "" : 'style="display:none"'}/>`;
  }).join("");
  const nodes = S.overview.stages.map((s, i) => {
    const p = nodePos(i); const words = s.label.split(" "); const mid = Math.ceil(words.length / 2);
    const lines = s.label.length > 18 ? [words.slice(0, mid).join(" "), words.slice(mid).join(" ")] : [s.label];
    return `<g class="node" data-node="${s.id}" transform="translate(${p.x},${p.y})" tabindex="0"><title>${esc(s.description)}</title>
      <rect width="${NODE_W}" height="${NODE_H}" rx="6"/><text class="num" x="10" y="16">${String(i + 1).padStart(2, "0")}</text>
      ${lines.map((l, j) => `<text x="10" y="${lines.length === 1 ? 38 : 32 + j * 15}">${esc(l)}</text>`).join("")}</g>`;
  }).join("");
  svg.innerHTML = edges + nodes;
  $$("#pipeline .node").forEach((n) => n.addEventListener("click", () => { S.follow = false; S.selectedNode = n.dataset.node; paintPipeline(); renderInspector(n.dataset.node); }));
}
function paintPipeline() {
  $$("#pipeline .node").forEach((n) => { n.setAttribute("class", `node ${S.nodeState[n.dataset.node] || ""} ${S.selectedNode === n.dataset.node ? "selected" : ""}`); });
  $$("#pipeline .edge").forEach((p) => {
    const on = S.traversed.has(p.dataset.edge);
    const [, target] = p.dataset.edge.split(">");
    p.classList.toggle("on", on);
    p.classList.toggle("flow", on && S.nodeState[target] === "active");
    if (p.classList.contains("cond")) p.style.display = on ? "" : "none";
  });
}

function resetAgent() {
  S.lastEvent = 0; S.nodeState = {}; S.traversed = new Set(); S.lastStarted = null; S.payloads = {}; S.epochs = [];
  S.selectedNode = null; S.follow = true; S.cases = null;
  $("#log").innerHTML = ""; $("#inspector").innerHTML = ""; $("#now-progress").hidden = true;
  paintPipeline();
}

async function attachLatestRun() {
  clearTimeout(S.pollTimer);
  const runs = (await api(`/api/runs?domain=${S.domain}`)).runs;
  const run = runs.find((r) => ["queued", "running", "awaiting_approval"].includes(r.status)) || runs[0];
  resetAgent();
  if (!run) { S.run = null; $("#now-step").textContent = "Idle"; $("#now-msg").textContent = "Start a run: every highlighted node is a real LangGraph event."; renderAgentButton(); renderResult(null); return; }
  await attach(run.run_id);
}

async function attach(runId) {
  clearTimeout(S.pollTimer); resetAgent();
  S.run = await api(`/api/runs/${runId}`);
  renderAgentButton();
  await poll(true);
}

function renderAgentButton() {
  const busy = S.overview.active.length > 0 || (S.run && ["queued", "running", "awaiting_approval"].includes(S.run.status));
  $("#agent-run").disabled = busy || !S.image;
  const r = S.run;
  $("#agent-note").innerHTML = r ? `Showing run <b>${esc(r.run_id)}</b> on ${esc(r.image_name)} — ${esc(r.status.replace(/_/g, " "))}${r.status === "completed" || r.status === "failed" ? " · recorded events, replayed from the database" : ""}.` : "No run yet for this use case.";
}

async function startAgent() {
  if (!S.image) return toast("Choose an image first", true);
  try {
    $("#agent-run").disabled = true;
    const { run_id } = await api("/api/runs", { method: "POST", body: { domain: S.domain, image: S.image.path } });
    S.overview = await api("/api/overview"); renderNavStatus();
    toast("Agent started — following the real graph events");
    await attach(run_id);
  } catch (err) { toast(err.message, true); renderAgentButton(); }
}

async function poll(initial = false) {
  if (!S.run) return;
  const runId = S.run.run_id;
  try {
    const { events } = await api(`/api/runs/${runId}/events?after=${S.lastEvent}`);
    events.forEach((e) => applyEvent(e, initial));
    if (events.length) { S.lastEvent = events[events.length - 1].id; paintPipeline(); }
    const before = S.run.status;
    S.run = await api(`/api/runs/${runId}`);
    if (S.run.status !== before || initial) { renderAgentButton(); if (["completed", "failed"].includes(S.run.status)) { S.overview = await api("/api/overview"); renderNavStatus(); renderResult(S.run); } }
    if (initial && ["completed", "failed"].includes(S.run.status)) renderResult(S.run);
    if (S.run.status === "awaiting_approval" && !$("#approval")) renderInspector("human_approval");
  } catch (err) { console.warn(err); }
  if (S.run && S.run.run_id === runId && ["queued", "running", "awaiting_approval"].includes(S.run.status)) S.pollTimer = setTimeout(() => poll(), 1400);
}

const stageLabel = (id) => S.overview.stages.find((s) => s.id === id)?.label || id || "";
function applyEvent(e, quiet) {
  const st = e.stage;
  if (e.kind === "stage_started") {
    if (S.lastStarted && S.lastStarted !== st) S.traversed.add(`${S.lastStarted}>${st}`);
    S.lastStarted = st; S.nodeState[st] = "active";
    $("#now-step").textContent = `Now · ${stageLabel(st)}`; $("#now-msg").textContent = e.message; $("#now-progress").hidden = true;
    if (S.follow) { S.selectedNode = st; renderInspector(st); }
  } else if (e.kind === "stage_completed") {
    S.nodeState[st] = "done"; S.payloads[st] = e.payload;
    $("#now-msg").textContent = e.message;
    if (S.follow) { S.selectedNode = st; renderInspector(st); }
  } else if (e.kind === "stage_failed") {
    if (st) S.nodeState[st] = "failed"; $("#now-msg").textContent = e.message;
  } else if (e.kind === "progress") {
    const bar = $("#now-progress"); bar.hidden = false; bar.firstElementChild.style.width = `${(100 * e.payload.done) / e.payload.total}%`;
    $("#now-step").textContent = `Now · ${stageLabel(st)} · ${e.message}`;
  } else if (e.kind === "approval_requested") {
    S.nodeState.human_approval = "waiting"; S.follow = true; S.selectedNode = "human_approval"; renderInspector("human_approval");
  } else if (e.kind === "epoch") {
    S.epochs.push(e.payload); if (S.selectedNode === "retrain") renderInspector("retrain");
  }
  if (e.kind !== "progress") {
    const cls = e.kind === "stage_failed" ? "fail" : e.kind === "approval_requested" ? "wait" : "";
    const label = e.kind === "stage_started" ? `→ ${stageLabel(st)}` : e.kind === "stage_completed" ? `✓ ${stageLabel(st)}` : e.kind === "epoch" ? "· epoch" : e.kind.replace(/_/g, " ");
    const li = document.createElement("li"); li.className = cls;
    li.innerHTML = `<time>${time(e.ts)}</time><b>${esc(label)}</b>${e.kind === "stage_started" ? "" : ` — ${esc(e.message)}`}`;
    $("#log").prepend(li);
  }
}

/* ------------------------------------------------------------------ inspector (intermediate results) */
function renderInspector(stage) {
  const p = S.payloads[stage]; const box = $("#inspector"); const d = domainOf(S.run?.domain);
  const meta = S.overview.stages.find((s) => s.id === stage);
  let html = `<h5>${esc(meta?.label)} — ${esc(meta?.description)}</h5>`;
  if (stage === "human_approval" && S.run?.status === "awaiting_approval") { renderApproval(); return; }
  if (stage === "retrain" && S.epochs.length) html += epochView();
  if (!p) { box.innerHTML = html + (S.nodeState[stage] === "active" ? `<p class="muted">Running…</p>` : `<p class="muted">Not reached in this run.</p>`); return; }
  switch (stage) {
    case "load_inputs": case "initial_inference":
      html += `<div style="max-width:420px">${frame(p.image, { gt: p.ground_truth, objects: p.objects, preds: p.predictions || [] })}</div>${legend(true)}`; break;
    case "identify_failures":
      html += p.failures.length ? objChips(p.failures) : `<p>No failures on the original image. The agent will look for conditions that break it.</p>`; break;
    case "analyze_conditions": {
      const conds = [...new Set(p.rows.map((r) => r.condition))]; const sevs = [...new Set(p.rows.map((r) => r.severity))];
      html += `<div class="heat"><div class="row"><span></span>${sevs.map((s) => `<span class="muted small">severity ${s}</span>`).join("")}</div>${conds.map((c) => `<div class="row"><span>${esc(condLabel(c, S.run.domain))}</span>${sevs.map((s) => { const r = p.rows.find((x) => x.condition === c && x.severity === s); const bad = 1 - r.recall; return `<div class="cell" style="background:color-mix(in srgb, var(--before) ${Math.round(bad * 100)}%, #2a2a27)" title="${r.correct}/${r.objects} correct, ${r.false_positives} false positives">${pct(r.recall, 0)}</div>`; }).join("")}</div>`).join("")}</div><p class="muted small">Recall of the annotated objects on this image under each probe.</p>
      <div class="strip">${p.rows.map((r) => `<div>${frame(r.image, { caption: `${condLabel(r.condition, S.run.domain)} ${r.severity}` })}</div>`).join("")}</div>`; break;
    }
    case "select_stress_conditions":
      html += `<p>Strategy: <b>${esc(p.strategy)}</b> · severity band ${p.band[0].toFixed(2)}–${p.band[1].toFixed(2)}</p><div class="rank">${p.ranking.map((r) => `<div class="${r.selected ? "sel" : ""}"><span>${r.selected ? "● " : ""}${esc(r.label)}</span><span class="muted">${esc(r.reason)}</span><span>score ${r.score.toFixed(3)}</span></div>`).join("")}</div>`; break;
    case "generate_hard_cases":
      html += `<p>${p.selected} variants of your image · ${p.related} from related training images</p><div class="strip">${p.images.map((i) => `<div>${frame(i.url, { caption: `${i.origin === "selected" ? "yours" : "related"} · ${condLabel(i.condition, S.run.domain)} ${i.severity.toFixed(2)}` })}</div>`).join("")}</div>`; break;
    case "evaluate_generated":
      html += `<p>${p.failing} of ${p.total} generated images expose a failure.</p><div class="strip">${p.examples.map((x) => `<div style="width:220px">${frame(x.url, { gt: x.ground_truth, objects: x.objects, preds: x.predictions, caption: `${x.origin === "selected" ? "yours" : "related"} · ${condLabel(x.condition, S.run.domain)}` })}</div>`).join("")}</div>${legend(true)}`; break;
    case "verify_failures":
      html += `<div class="kv">${Object.entries(p).map(([k, v]) => `<div><b>${v}</b><span>${esc(k.replace(/_/g, " "))}</span></div>`).join("")}</div>`; break;
    case "freeze_heldout":
      html += `<div class="kv"><div><b>${pct(p.stressed.recall)}</b><span>stressed recall (before)</span></div><div><b>${pct(p.clean.recall)}</b><span>clean recall (before)</span></div><div><b>${p.stressed.images + p.clean.images}</b><span>held-out images</span></div><div><b>${p.stressed.fn + p.clean.fn}</b><span>cases failing now</span></div></div>`; break;
    case "human_approval":
      html += `<p>Reviewer <b>${esc(p.reviewer)}</b>: ${p.approved_cases} approved, ${p.rejected_cases} rejected.</p>`; break;
    case "prepare_dataset":
      html += `<div class="kv"><div><b>${p.hard_cases}</b><span>approved hard cases</span></div><div><b>${p.replay}</b><span>clean replay</span></div><div><b>${p.total}</b><span>training images</span></div><div><b>${esc(p.leakage_check)}</b><span>leakage check</span></div></div>`; break;
    case "regression_evaluation": {
      const t = p.totals; html += `<div class="kv"><div><b>${t.recovered_pct === null ? "n/a" : t.recovered_pct.toFixed(1) + "%"}</b><span>previously failed recovered</span></div><div><b>${t.recovered}/${t.previously_failed}</b><span>recovered</span></div><div><b>${t.newly_broken}</b><span>newly broken</span></div><div><b class="gate ${p.gate.status}">${p.gate.status}</b><span>regression gate</span></div></div><button class="btn small" data-goto="3" style="margin-top:12px">Open the full comparison →</button>`; break;
    }
    case "register_model": case "report": case "store_hard_cases": case "retrain":
      html += `<pre class="muted small" style="white-space:pre-wrap">${esc(JSON.stringify(p, null, 1))}</pre>`; break;
  }
  box.innerHTML = html;
}

function epochView() {
  const losses = S.epochs.map((e) => Object.values(e.losses).reduce((a, b) => a + b, 0));
  const max = Math.max(...losses), min = Math.min(...losses), n = losses.length;
  const pts = losses.map((v, i) => `${n === 1 ? 0 : (i / (n - 1)) * 300},${80 - ((v - min) / (max - min || 1)) * 70}`).join(" L");
  const last = S.epochs[n - 1];
  return `<p>Epoch ${last.epoch} of ${last.epochs} · ${Object.entries(last.losses).map(([k, v]) => `${esc(k)} ${v.toFixed(3)}`).join(" · ")}</p><svg class="spark" viewBox="0 0 300 90" preserveAspectRatio="none"><path d="M${pts}"/></svg><p class="muted small">Total training loss per epoch (real Ultralytics values).</p>`;
}

async function renderApproval() {
  const { cases } = await api(`/api/runs/${S.run.run_id}/cases`);
  const reviewer = store.get("perceptron.reviewer", "");
  $("#inspector").innerHTML = `<div class="approval" id="approval"><p class="eyebrow" style="color:#ffd36b">Human approval required</p>
    <p>${cases.length} verified hard cases. Training never starts without your approval. Untick any case whose label you do not trust.</p>
    <div class="approval-grid">${cases.map((c) => `<label data-case="${esc(c.case_id)}"><input type="checkbox" checked> keep${frame(c.image_url, { gt: c.ground_truth, objects: c.pred_before.objects, preds: c.pred_before.predictions })}${esc(condLabel(c.condition, c.domain))} ${c.severity.toFixed(2)} · ${c.n_failed}/${c.n_objects} failed · ${c.origin === "selected" ? "your image" : "related"}</label>`).join("")}</div>
    <div class="approval-actions"><label class="field"><span>Reviewer name</span><input type="text" id="reviewer" value="${esc(reviewer)}" placeholder="your name"></label>
    <button class="btn glow" id="approve">Approve batch and retrain</button><button class="btn" id="reject">Reject batch</button></div></div>`;
  $$("#approval label[data-case] input").forEach((i) => i.addEventListener("change", () => i.parentElement.classList.toggle("rej", !i.checked)));
  const send = async (approved) => {
    const name = $("#reviewer").value.trim(); if (!name) return toast("Enter a reviewer name", true);
    store.set("perceptron.reviewer", name);
    const rejected = $$("#approval label[data-case]").filter((l) => !l.querySelector("input").checked).map((l) => l.dataset.case);
    try { await api(`/api/runs/${S.run.run_id}/review`, { method: "POST", body: { approved, reviewer: name, rejected_case_ids: rejected } }); toast(approved ? "Approved — retraining starts" : "Batch rejected"); S.nodeState.human_approval = "active"; paintPipeline(); setTimeout(() => poll(), 800); }
    catch (err) { toast(err.message, true); }
  };
  $("#approve").addEventListener("click", () => send(true));
  $("#reject").addEventListener("click", () => send(false));
}

/* ------------------------------------------------------------------ 04 result */
async function renderResult(run) {
  const box = $("#result");
  let shown = run && run.summary?.recovery ? run : null;
  if (!shown) {
    const runs = (await api(`/api/runs?domain=${S.domain}`)).runs;
    shown = runs.find((r) => r.summary?.recovery) || null;
  }
  if (!shown) {
    box.innerHTML = `<p class="eyebrow">04 — Improvement</p><h2 class="display-sm">The <em>before → after</em> appears here.</h2><p class="empty">${run && !["completed", "failed"].includes(run.status) ? "The current run has not reached the regression evaluation yet." : run?.summary?.skip_reason ? esc(run.summary.skip_reason) : "No completed closed-loop run with a retrained model yet for this use case."}</p>`;
    return;
  }
  const s = shown.summary, rec = s.recovery.stressed, t = rec.totals, b = s.before, a = s.after, d = domainOf(shown.domain);
  const conds = s.selection.conditions.map((c) => condLabel(c, shown.domain)).join(" + ");
  const delta = (x, y, invert = false) => { if (x == null || y == null) return ""; const v = y - x; const good = invert ? v < 0 : v > 0; return `<span class="${v === 0 ? "" : good ? "up" : "down"}">${v >= 0 ? "+" : ""}${(100 * v).toFixed(1)} pts</span>`; };
  box.innerHTML = `<p class="eyebrow">04 — Improvement · ${esc(d.title)} · run ${esc(shown.run_id)} · ${esc(shown.image_name)}</p>
    <div class="ba reveal in">
      <div class="side before"><div class="lbl">Before closed-loop learning</div><div class="big">${pct(b.stressed.recall, 0)}</div><div class="sub">${esc(shown.parent_model)} · held-out recall under ${esc(conds)}</div></div>
      <div class="arrow">→</div>
      <div class="side after"><div class="lbl">After closed-loop learning</div><div class="big">${pct(a.stressed.recall, 0)}</div><div class="sub">${esc(shown.candidate_model)} · same ${b.stressed.images} held-out images, never trained on</div></div>
    </div>
    <div class="headline">
      <div class="recovered"><div class="num">${t.recovered_pct === null ? "n/a" : t.recovered_pct.toFixed(1) + "%"}</div>
        <div class="cap">of the <b>${t.previously_failed}</b> held-out ${esc(d.object_word)}s the original model failed under ${esc(conds)}, <b>${t.recovered}</b> are now predicted correctly.</div></div>
      <div class="stack"><div class="stackbar"><span class="rec" style="flex-grow:${t.recovered}">${t.recovered} recovered</span><span class="rem" style="flex-grow:${t.remaining}">${t.remaining} remaining</span></div>
        <div class="counts"><div><b>${t.previously_failed}</b><span>previously failed</span></div><div><b>${t.recovered}</b><span>recovered</span></div><div><b>${t.remaining}</b><span>still failing</span></div><div><b>${t.newly_broken}</b><span>newly broken</span></div></div>
        <p class="muted small">Previously failed cases recovered = recovered ÷ previously failed. "Newly broken" counts held-out ${esc(d.object_word)}s the original model got right and the updated model gets wrong.</p>
        <p>Regression gate <span class="gate ${s.gate.status}">${s.gate.status}</span> ${s.gate.status === "PASS" ? `— ${esc(shown.candidate_model)} is now the current model.` : `— the original model stays in service.`}</p></div>
    </div>
    <div class="cols">
      <div><h3 class="section-title">Held-out performance</h3><table class="table"><thead><tr><th>Set</th><th>Metric</th><th>Before</th><th>After</th><th>Change</th></tr></thead><tbody>
        ${[["Stressed", "stressed"], ["Clean (regression)", "clean"]].flatMap(([lbl, k]) => ["recall", "precision", "f1"].map((m, i) => `<tr><td>${i ? "" : lbl}</td><td>${m}</td><td>${num(b[k][m])}</td><td>${num(a[k][m])}</td><td>${delta(b[k][m], a[k][m])}</td></tr>`)).join("")}
      </tbody></table></div>
      <div><h3 class="section-title">Regression checks</h3><table class="table"><tbody>${(s.gate.checks || []).map((c) => `<tr><td>${c.passed ? "✓" : "✗"}</td><td>${esc(c.text)}</td></tr>`).join("") || `<tr><td>${esc(s.gate.reasons.join("; "))}</td></tr>`}</tbody></table></div>
    </div>
    <div class="cols">
      <div><h3 class="section-title">By ${esc(d.object_word)} class</h3>${breakdown(rec.by_class)}</div>
      <div><h3 class="section-title">By observation condition</h3>${breakdown(rec.by_condition, (k) => condLabel(k, shown.domain))}
      <h3 class="section-title">Clean images</h3>${breakdown(s.recovery.clean.by_condition, () => "clean (no condition)")}</div>
    </div>
    <p class="muted small">Held-out images come from a fixed ${d.pool.heldout}-image pool of the ${esc(d.subtitle.split(" · ")[0])} validation split that is never shown in the picker and never used for training; the leakage check verified this for this run.</p>`;
}
function breakdown(map, label = (k) => k) {
  return `<table class="table"><thead><tr><th></th><th>Failed before</th><th>Recovered</th><th>Newly broken</th><th style="width:30%">Recovered %</th></tr></thead><tbody>${Object.entries(map).map(([k, v]) => `<tr><td>${esc(label(k))}</td><td>${v.previously_failed}</td><td>${v.recovered}</td><td>${v.newly_broken}</td><td><div class="bar"><i style="width:${v.recovered_pct ?? 0}%"></i></div> ${v.recovered_pct === null ? "n/a" : v.recovered_pct.toFixed(0) + "%"}</td></tr>`).join("")}</tbody></table>`;
}

/* ------------------------------------------------------------------ Training History */
async function renderHistory() {
  const [{ runs }, research] = await Promise.all([api("/api/runs"), api("/api/research-experiments").catch(() => ({ phase2_3: [], phase4: [] }))]);
  const box = $("#history");
  const modelHtml = `<h3 class="section-title">Registered models &amp; rollback targets</h3><table class="table"><thead><tr><th>Domain</th><th>Version</th><th>Status</th><th>Parent</th><th>Active</th><th>SHA-256</th></tr></thead><tbody>${S.overview.domains.flatMap((d) => (d.models || []).map((m) => `<tr><td>${esc(d.title)}</td><td><code>${esc(m.version)}</code></td><td>${esc(m.status)}</td><td>${esc(m.parent || "—")}</td><td>${m.is_current ? "<b>ACTIVE</b>" : "—"}</td><td><code>${esc(m.sha256 || "—")}</code></td></tr>`)).join("")}</tbody></table>`;
  const runsHtml = !runs.length ? `<p class="empty">No orchestrated closed-loop runs yet. Start one from the Test Lab.</p>` :
    S.overview.domains.map((d) => [d, runs.filter((r) => r.domain === d.key).reverse()]).filter(([, rs]) => rs.length).map(([d, rs]) => `<h3 class="section-title">${esc(d.title)} — orchestrated runs</h3><div class="capability">${rs.map((r, i) => { const t = r.summary?.recovery?.stressed?.totals; const s = r.summary; const wf = r.status === "completed" ? "Workflow completed" : esc(r.status.replace(/_/g, " ")); return `<div class="cap-card"><div class="d">Run ${i + 1} · ${date(r.created_at)}</div><div class="p ${t ? "" : "na"}">${t && t.recovered_pct !== null ? t.recovered_pct.toFixed(1) + "%" : esc(r.status.replace(/_/g, " "))}</div><div class="small">${t ? `recovered · stressed recall ${pct(s.before.stressed.recall, 0)} → ${pct(s.after.stressed.recall, 0)}` : esc(s?.skip_reason || s?.error || "no retrained model")}</div>${s?.gate ? `<div style="margin-top:8px"><span class="gate ${s.gate.status}">${s.gate.status === "PASS" ? "PASS · Promoted" : s.gate.status + " · Parent retained"}</span></div>` : ""}<div class="small muted" style="margin-top:6px">${wf} · ${esc(r.parent_model)} → ${esc(r.candidate_model || "—")}</div></div>`; }).join("")}</div>`).join("") +
    `<h3 class="section-title">All orchestrated runs</h3><div class="runs">${runs.map((r) => { const t = r.summary?.recovery?.stressed?.totals; return `<div class="run-row" data-run="${esc(r.run_id)}"><img src="${esc(r.image_url)}" alt=""><div><div class="t">${esc(domainOf(r.domain)?.title)} · ${esc(r.image_name)}</div><div class="s">${date(r.created_at)} · ${esc(r.run_id)}</div></div><div class="hide-sm"><div class="s">conditions</div>${esc((r.summary?.selection?.conditions || []).map((c) => condLabel(c, r.domain)).join(", ") || "—")}</div><div class="hide-sm"><div class="s">hard cases · approved</div>${r.cases.total} · ${r.cases.approved}</div><div class="hide-sm"><div class="s">status</div>${r.summary?.gate ? `<span class="gate ${r.summary.gate.status}">${r.summary.gate.status}</span>` : esc(r.status.replace(/_/g, " "))}</div><div class="pct">${t && t.recovered_pct !== null ? t.recovered_pct.toFixed(1) + "%" : ""}</div></div><div class="run-detail" id="detail-${esc(r.run_id)}" hidden></div>`; }).join("")}</div>`;
  const p4 = research.phase4 || [];
  const p23 = research.phase2_3 || [];
  const parity = research.parity_audit || [];
  const resHtml = (p4.length || p23.length || parity.length) ? `<h3 class="section-title">Standalone research &amp; parity audit runs (separate from live DB runs)</h3><table class="table"><thead><tr><th>Experiment</th><th>Category</th><th>Domain</th><th>Clean F1</th><th>Stressed F1</th><th>Recovered / Broken</th><th>KD</th><th>Gate</th></tr></thead><tbody>${[
    ...p23.map((r) => ({ ...r, cat: "research", kd_weight: "—" })),
    ...p4.map((r) => ({ ...r, cat: "phase4_research" })),
    ...parity.map((r) => ({ job_id: r.run_id, cat: r.source, domain: "idd", clean_f1: r.after_clean_f1 ?? r.repro_clean_f1, stressed_f1: r.after_stressed_f1 ?? r.repro_stressed_f1, recovered: r.recovery?.recovered ?? "—", newly_broken: r.recovery?.newly_broken ?? "—", kd_weight: r.train_telemetry?.kd_weight ?? 0.5, gate_status: r.gate?.status ?? r.repro_gate })),
  ].map((r) => `<tr><td><code>${esc(r.job_id)}</code></td><td class="small">${esc(r.cat)}</td><td>${esc(r.domain)}</td><td>${num(r.clean_f1)}</td><td>${num(r.stressed_f1)}</td><td>${r.recovered ?? "—"} / ${r.newly_broken ?? "—"}</td><td>${esc(String(r.kd_weight ?? "—"))}</td><td><span class="gate ${esc(r.gate_status)}">${esc(r.gate_status)}</span></td></tr>`).join("")}</tbody></table>` : "";
  box.innerHTML = modelHtml + runsHtml + resHtml;
  $$(".run-row").forEach((row) => row.addEventListener("click", () => toggleRun(row.dataset.run)));
}

async function toggleRun(runId) {
  const box = $(`#detail-${CSS.escape(runId)}`);
  if (!box.hidden) { box.hidden = true; return; }
  box.hidden = false; box.innerHTML = `<p class="muted">Loading…</p>`;
  const [r, ev, log] = await Promise.all([api(`/api/runs/${runId}`), api(`/api/runs/${runId}/events`), api(`/api/runs/${runId}/log?lines=120`)]);
  const s = r.summary || {}, epochs = ev.events.filter((e) => e.kind === "epoch").map((e) => e.payload);
  const t = s.recovery?.stressed?.totals;
  box.innerHTML = `<div class="cols"><div><h3 class="section-title">Run</h3><table class="table"><tbody>
    <tr><td>Domain · image</td><td>${esc(domainOf(r.domain)?.title)} · ${esc(r.image_name)}</td></tr>
    <tr><td>Pipeline execution</td><td>${esc(r.status)}${s.gate ? ` · Candidate ${s.gate.status === "PASS" ? "PROMOTED" : "REJECTED (parent retained)"}` : ""}${r.error ? ` — ${esc(r.error)}` : ""}${s.skip_reason ? ` — ${esc(s.skip_reason)}` : ""}</td></tr>
    <tr><td>Eval benchmark (run-specific)</td><td>${esc((s.selection?.conditions || []).map((c) => condLabel(c, r.domain)).join(", ") || "—")}${s.selection ? ` · severity ${s.selection.band[0].toFixed(2)}–${s.selection.band[1].toFixed(2)} (${esc(s.selection.strategy)})` : ""}</td></tr>
    <tr><td>Generated · failing · verified</td><td>${s.n_generated ?? "—"} · ${s.n_failing ?? "—"} · ${s.n_verified ?? "—"}</td></tr>
    <tr><td>Approved by</td><td>${s.approval ? `${esc(s.approval.reviewer)} (${s.approval.approved_cases} approved, ${s.approval.rejected_cases} rejected)` : "—"}</td></tr>
    <tr><td>Training set &amp; sequences</td><td>${s.dataset ? `${s.dataset.hard_cases} hard cases + ${s.dataset.replay} replay = ${s.dataset.total} images${s.dataset.unique_total_sequences ? ` (${s.dataset.unique_total_sequences} independent sequences)` : ""}${s.dataset.readiness ? ` · readiness ${esc(s.dataset.readiness.status)}` : ""} · leakage ${esc(s.dataset.leakage_check)}` : "—"}</td></tr>
    <tr><td>Strategy &amp; KD</td><td>${s.train_telemetry ? `${s.train_telemetry.kd_enabled ? `Teacher-Student KD (w=${s.train_telemetry.kd_weight}, conf≥${s.train_telemetry.kd_conf_thresh})` : "Standard SGD fine-tuning"} · ${s.train_telemetry.optimizer_steps} steps · ${esc(s.train_telemetry.device)}` : "—"}</td></tr>
    <tr><td>Parent → Candidate</td><td>${esc(r.parent_model)} → ${esc(r.candidate_model || "—")}</td></tr>
    <tr><td>Settings</td><td class="small">${esc(Object.entries(r.config).map(([k, v]) => `${k}=${v}`).join(", "))}</td></tr></tbody></table></div>
    <div><h3 class="section-title">Before → after</h3>${s.before && s.after ? `<table class="table"><thead><tr><th>Held-out</th><th>Before</th><th>After</th></tr></thead><tbody>${["stressed", "clean"].flatMap((k) => ["recall", "precision", "f1"].map((m) => `<tr><td>${k} ${m}</td><td>${num(s.before[k][m])}</td><td>${num(s.after[k][m])}</td></tr>`)).join("")}<tr><td>previously failed recovered</td><td colspan="2"><b>${t.recovered_pct === null ? "n/a" : t.recovered_pct.toFixed(1) + "%"}</b> (${t.recovered}/${t.previously_failed}, ${t.newly_broken} newly broken)</td></tr></tbody></table><p>Regression <span class="gate ${s.gate.status}">${s.gate.status}</span> ${esc(s.gate.reasons.join("; "))}</p>` : `<p class="muted">No retrained model in this run.</p>`}
    ${epochs.length ? `<h3 class="section-title">Training epochs</h3><table class="table"><thead><tr><th>Epoch</th>${Object.keys(epochs[0].losses).map((k) => `<th>${esc(k)}</th>`).join("")}</tr></thead><tbody>${epochs.map((e) => `<tr><td>${e.epoch}/${e.epochs}</td>${Object.values(e.losses).map((v) => `<td>${v.toFixed(3)}</td>`).join("")}</tr>`).join("")}</tbody></table>` : ""}</div></div>
    <h3 class="section-title">Training log</h3><div class="logbox">${esc(log.lines.join("\n")) || "No log output."}</div>
    <p style="margin-top:16px"><button class="btn small" data-open-run="${esc(r.run_id)}">Open in Test Lab</button></p>`;
  $(`[data-open-run]`, box).addEventListener("click", async () => { location.hash = "#lab"; if (S.domain !== r.domain) await selectDomain(r.domain); await attach(r.run_id); goTo(2); });
}

/* ------------------------------------------------------------------ Hard Cases */
const HC = { filters: { domain: "", failure_type: "", condition: "", severity: "", run_id: "", approval: "" }, all: [], shown: 0, ids: false };
async function renderCases() {
  const q = new URLSearchParams({ ...Object.fromEntries(Object.entries(HC.filters).filter(([, v]) => v)), size: 500 });
  const data = await api(`/api/hard-cases?${q}`);
  const opt = (name, label, values, fmt = (v) => v) => `<label class="field"><span>${label}</span><select data-filter="${name}"><option value="">All</option>${values.map((v) => `<option value="${esc(v)}" ${HC.filters[name] === v ? "selected" : ""}>${esc(fmt(v))}</option>`).join("")}</select></label>`;
  $("#case-filters").innerHTML = opt("domain", "Use case", S.overview.domains.map((d) => d.key), (k) => domainOf(k)?.title) +
    opt("failure_type", "Failure type", data.facets.failure_types, (v) => v.replace(/_/g, " ")) +
    opt("condition", "Observation condition", data.facets.conditions, (v) => condLabel(v, HC.filters.domain || S.domain)) +
    opt("severity", "Severity", ["low", "medium", "high"]) + opt("run_id", "Campaign", data.facets.runs) +
    opt("approval", "Approval status", ["pending", "approved", "rejected"]) +
    `<label class="toggle"><input type="checkbox" id="show-ids" ${HC.ids ? "checked" : ""}> Show identifiers</label>`;
  $$("[data-filter]").forEach((s) => s.addEventListener("change", () => { HC.filters[s.dataset.filter] = s.value; renderCases(); }));
  $("#show-ids").addEventListener("change", (e) => { HC.ids = e.target.checked; paintCases(); });
  // representative first: round-robin over (condition, main failure type)
  const groups = {};
  data.cases.forEach((c) => { const k = `${c.condition}|${c.failure_types[0]}`; (groups[k] ||= []).push(c); });
  const rep = []; const lists = Object.values(groups);
  for (let i = 0; rep.length < data.cases.length; i++) lists.forEach((l) => l[i] && rep.push(l[i]));
  HC.all = rep; HC.shown = Math.min(6, rep.length); paintCases();
}
function paintCases() {
  const grid = $("#case-grid");
  if (!HC.all.length) { grid.innerHTML = `<p class="empty">No hard cases match. Run the closed-loop agent to discover some.</p>`; $("#case-more").hidden = true; return; }
  grid.innerHTML = HC.all.slice(0, HC.shown).map((c, i) => { const types = c.failure_types.filter((t) => t !== "false_positive"); return `<div class="case reveal" data-i="${i}">${frame(c.image_url, { gt: c.ground_truth, objects: c.pred_before.objects, preds: c.pred_before.predictions })}
    <div class="ct">${c.n_failed} of ${c.n_objects} ${esc(domainOf(c.domain)?.object_word)}s failed</div>
    <div class="cs">${esc(condLabel(c.condition, c.domain))} · severity ${c.severity.toFixed(2)} · ${esc(domainOf(c.domain)?.title)} · ${esc(types.map((t) => t.replace(/_/g, " ")).join(", "))}</div>
    <div class="cs"><span class="badge ${c.approval}">${c.approval}</span> ${c.pred_after ? "· updated prediction available" : ""}</div>
    ${HC.ids ? `<div class="cs small" style="font-family:var(--mono)">${esc(c.case_id)} · ${esc(c.source_image.split("/").pop())} · sha ${esc(c.sha256.slice(0, 12))}</div>` : ""}</div>`; }).join("");
  $$("#case-grid .case").forEach((el) => el.addEventListener("click", () => openCase(HC.all[+el.dataset.i])));
  $("#case-more").hidden = HC.shown >= HC.all.length;
  $("#case-more").textContent = HC.shown <= 6 ? `Browse all ${HC.all.length} hard cases` : "Show more";
  observeReveal();
}
$("#case-more").addEventListener("click", () => { HC.shown = Math.min(HC.all.length, HC.shown + 12); paintCases(); });

function openCase(c) {
  const after = c.pred_after;
  const statusRows = c.ground_truth.map((g, i) => { const b = c.pred_before.objects[i]?.status; const a = after?.objects[i]?.status; return `<tr><td>${esc(g.class_name)}</td><td class="${b === "correct" ? "up" : "down"}">${esc((b || "").replace(/_/g, " "))}</td><td class="${a === "correct" ? "up" : a ? "down" : ""}">${a ? esc(a.replace(/_/g, " ")) : "—"}</td></tr>`; }).join("");
  $("#modal-body").innerHTML = `<p class="eyebrow">${esc(domainOf(c.domain)?.title)} · ${esc(condLabel(c.condition, c.domain))} · severity ${c.severity.toFixed(2)} · ${c.origin === "selected" ? "variant of the selected image" : "related training image"}</p>
    <h2 class="display-sm" style="max-width:none">${c.n_failed} of ${c.n_objects} ${esc(domainOf(c.domain)?.object_word)}s <em>failed</em></h2>
    <div class="trio"><div><p class="eyebrow">Original (ground truth)</p>${frame(c.source_url, { gt: c.ground_truth })}</div>
      <div><p class="eyebrow">Stressed · previous prediction</p>${frame(c.image_url, { gt: c.ground_truth, objects: c.pred_before.objects, preds: c.pred_before.predictions })}<p class="small muted">${esc(c.model_before)}</p></div>
      <div><p class="eyebrow">Updated prediction</p>${after ? frame(c.image_url, { gt: c.ground_truth, objects: after.objects, preds: after.predictions }) + `<p class="small muted">${esc(c.model_after)} · ${esc(after.note)}</p>` : `<p class="empty">${c.approval === "rejected" ? "Rejected by the reviewer; not used for training." : "Not retrained yet."}</p>`}</div></div>${legend()}
    <table class="table"><thead><tr><th>Ground-truth object</th><th>Previous</th><th>Updated</th></tr></thead><tbody>${statusRows}</tbody></table>
    <p class="small muted">Approval: <span class="badge ${c.approval}">${c.approval}</span>${c.reviewer ? ` by ${esc(c.reviewer)}` : ""}. Provenance: condition, severity and seed re-render this image bit-exactly (SHA-256 verified).${HC.ids ? ` ${esc(c.case_id)} · ${esc(c.source_image)} · seed ${c.seed}` : ""}</p>`;
  $("#modal").hidden = false;
}
$("#modal-close").addEventListener("click", () => ($("#modal").hidden = true));
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") $("#modal").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#modal").hidden = true; });

/* ------------------------------------------------------------------ Simulator */
async function renderSim() {
  const data = await api("/api/simulator");
  const box = $("#sim");
  const exp = data.experiments[0];
  const approaches = { frame_only: "Frame-only baseline", temporal: "Temporal model", open_loop: "Open loop (matched budget)", closed_loop: "Closed loop (agent)", closed_loop_random: "Closed loop, random policy" };
  box.innerHTML = `<p class="muted" style="max-width:70ch">The original research track: a procedural simulator controls physical state (defects) and observation conditions independently, so false physical-state alarms caused by observation change can be measured exactly. Numbers below are read from the finished experiment files.</p>
    <p><button class="btn primary" id="open-streamlit">${data.streamlit.running ? "Open" : "Launch"} the full simulator dashboard</button> <span class="muted small">opens the existing Streamlit research dashboard on port ${data.streamlit.port}</span></p>
    ${exp ? `<h3 class="section-title">Experiment ${esc(exp.id)}</h3><p class="muted small">Seeds ${esc(exp.seeds.join(", "))} · environments ${esc(exp.environments.join(", "))} · finished ${date(exp.finished_at)}. ${exp.seeds.length < 3 ? "Single seed: differences of a few points are within noise." : ""}</p>
      ${["test_clean", "test_hard", "test_heldout_combo"].map((split) => `<h4>${split}</h4><table class="table"><thead><tr><th>Approach</th><th>Balanced accuracy ↑</th><th>False alarms under shift ↓</th><th>Miss rate ↓</th></tr></thead><tbody>${Object.entries(exp.aggregate).map(([k, v]) => `<tr><td>${esc(approaches[k] || k)}</td><td>${num(v[split]?.balanced_accuracy?.mean)}</td><td>${num(v[split]?.false_alarm_rate_under_shift?.mean)}</td><td>${num(v[split]?.miss_rate?.mean)}</td></tr>`).join("")}</tbody></table>`).join("")}
      <h4>Round by round (test_hard balanced accuracy)</h4><table class="table"><tbody>${exp.round_curves.flatMap((s) => Object.entries(s.curves).map(([k, pts]) => `<tr><td>${esc(approaches[k] || k)} · seed ${s.seed}</td><td>${pts.map((p) => `r${p.round} ${num(p.balanced_accuracy)}${p.gate ? ` (${p.gate})` : ""}`).join(" → ")}</td></tr>`)).join("")}</tbody></table>` : `<p class="empty">No finished simulator experiment yet.</p>`}
    ${data.figures.length ? `<h3 class="section-title">Simulator environments</h3><div class="strip">${data.figures.map((f) => `<img src="${esc(f)}" alt="contact sheet" style="height:260px;width:auto;border-radius:3px">`).join("")}</div>` : ""}`;
  $("#open-streamlit").addEventListener("click", async () => {
    const r = await api("/api/simulator/launch", { method: "POST" });
    toast(data.streamlit.running ? "Opening…" : "Starting the simulator dashboard (a few seconds)…");
    setTimeout(() => window.open(r.url, "_blank", "noopener"), data.streamlit.running ? 0 : 5000);
  });
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  try {
    [S.overview, S.graph] = await Promise.all([api("/api/overview"), api("/api/graph")]);
  } catch (err) { document.body.insertAdjacentHTML("beforeend", `<p class="page">Could not reach the Perceptron server: ${esc(err.message)}</p>`); return; }
  renderNavStatus(); renderDomains(); setupTrack(); drawPipeline();
  $("#class-filter").addEventListener("change", (e) => { S.cls = e.target.value; loadImages(); });
  $("#image-select").addEventListener("change", (e) => chooseImage(e.target.value));
  $("#sp-severity").addEventListener("input", (e) => ($("#sp-sev-val").textContent = (+e.target.value).toFixed(2)));
  $("#sp-condition").addEventListener("change", (e) => { const c = domainOf().conditions.find((x) => x.name === e.target.value); $("#sp-note").textContent = c?.note ? `${c.label}: ${c.note}.` : ""; });
  $("#sp-run").addEventListener("click", runSinglePass);
  $("#agent-run").addEventListener("click", startAgent);
  await selectDomain(S.domain);
  route();
  setInterval(async () => { try { S.overview = await api("/api/overview"); renderNavStatus(); renderAgentButton(); } catch { /* server restarting */ } }, 10000);
}
boot();
