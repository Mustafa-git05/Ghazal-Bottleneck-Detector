"use strict";
// All names and IDs come from uploaded files, so they are only ever set as text, never as HTML.

const $ = (id) => document.getElementById(id);
// Named in style.css, so charts change with the light and dark theme.
const COLOR = { delayed: "var(--delayed)", failed: "var(--failed)", success: "var(--green)", line: "var(--track)", grid: "var(--border)", surface: "var(--surface)", muted: "var(--muted)", text: "var(--text)" };
const STATUS = { success: "On track", delayed: "Delayed", failed: "Failed" };
const FILTERS = [["stuck", "Stuck"], ["delayed", "Delayed"], ["failed", "Failed"], ["success", "On track"], ["all", "All"]];
const PAGE = 8;

let data = null;
let trace = null;
const view = { filter: "stuck", step: null, query: "", page: 0, selected: null };

// ---------- helpers
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in node ? (node[k] = v) : node.setAttribute(k, v);
  node.append(...children);
  return node;
}
function svg(tag, attrs = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
const num = (v) => v.toLocaleString("en", { maximumFractionDigits: v < 10 ? 1 : 0 });
const pct = (v) => (v * 100).toLocaleString("en", { maximumFractionDigits: 1 }) + "%";
const plural = (n, one, many = one + "s") => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;
const duration = (v) => { const s = num(v), u = data.settings.time_unit; return `${s} ${s === "1" ? u.slice(0, -1) : u}`; };
const parseDay = (iso) => new Date(iso + "T12:00:00");
const shortDay = (iso) => parseDay(iso).toLocaleDateString("en", { day: "numeric", month: "short" });
const longDay = (iso) => parseDay(iso).toLocaleDateString("en", { weekday: "short", day: "numeric", month: "short" });

async function api(path, options) {
  let res;
  try { res = await fetch(path, options); } catch { throw new Error("The Ghazal server is not responding. Check that it is still running."); }
  const body = await res.json().catch(() => null);
  if (res.ok) return body;
  const detail = body && body.detail;
  throw new Error(typeof detail === "string" ? detail : Array.isArray(detail) ? "Check the values in the form and try again." : "Something went wrong on the server.");
}

function showTip(x, y, value, label) {
  const tip = $("tip");
  tip.replaceChildren(el("b", { textContent: value }), document.createTextNode(label));
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - box.width - 8)) + "px";
  tip.style.top = Math.max(8, y - box.height - 12) + "px";
}
const hideTip = () => { $("tip").hidden = true; };
addEventListener("scroll", hideTip, true);

function niceTicks(max, count = 4) {
  const raw = max / count, mag = 10 ** Math.floor(Math.log10(raw));
  const size = [1, 2, 2.5, 5, 10].find((m) => m * mag >= raw) * mag;
  return Array.from({ length: Math.floor(max / size + 1e-9) + 1 }, (_, i) => i * size);
}

// Crosshair that snaps to the nearest point, for mouse, touch and arrow keys.
function crosshair(root, points, top, bottom, describe) {
  const line = svg("line", { y1: top, y2: bottom, stroke: COLOR.muted, visibility: "hidden" });
  const dot = svg("circle", { r: 5, fill: COLOR.text, stroke: COLOR.surface, "stroke-width": 2, visibility: "hidden" });
  root.append(line, dot);
  let at = points.length - 1;
  const show = (i) => {
    at = i;
    const p = points[i], box = root.getBoundingClientRect();
    line.setAttribute("x1", p.x); line.setAttribute("x2", p.x);
    dot.setAttribute("cx", p.x); dot.setAttribute("cy", p.y);
    line.setAttribute("visibility", "visible"); dot.setAttribute("visibility", "visible");
    showTip(box.left + p.x, box.top + p.y, ...describe(p));
  };
  const hide = () => { line.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); hideTip(); };
  root.addEventListener("pointermove", (e) => {
    const x = e.clientX - root.getBoundingClientRect().left;
    show(points.reduce((best, p, i) => (Math.abs(p.x - x) < Math.abs(points[best].x - x) ? i : best), 0));
  });
  root.addEventListener("pointerleave", hide);
  root.addEventListener("focus", () => { if (root.matches(":focus-visible")) show(at); });
  root.addEventListener("blur", hide);
  root.addEventListener("keydown", (e) => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!move) return;
    e.preventDefault();
    show(Math.max(0, Math.min(points.length - 1, at + move)));
  });
}

function simpleTable(headers, rows) {
  return el("table", {}, el("thead", {}, el("tr", {}, ...headers.map((h, i) => el("th", { textContent: h, className: i ? "n" : "" })))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c, i) => el("td", { textContent: c, className: i ? "n" : "" }))))));
}

// ---------- header and figures
function renderLead() {
  const { summary: s, dataset: d, model: m } = data;
  $("scope").textContent = d.sample ? "Sample data" : d.name;
  const counts = s.steps.map((x) => x.delayed + x.failed), top = Math.max(...counts);
  const worst = s.steps.filter((_, i) => top && counts[i] === top).map((x) => x.step);
  const often = top * worst.length === s.stuck ? "at" : "most often at"; // "at" when nothing is stuck elsewhere
  const where = !worst.length ? "" : worst.length === 1 ? `, ${often} step ${worst[0]}`
    : worst.length === 2 ? `, ${often} steps ${worst[0]} and ${worst[1]}` : "";
  $("finding").textContent = s.stuck
    ? `${s.stuck.toLocaleString("en")} of ${plural(s.total, "process", "processes")} ${s.stuck === 1 ? "is" : "are"} stuck${where}`
    : s.total === 1 ? "The only process is on track" : `All ${s.total.toLocaleString("en")} processes are on track`;

  const notes = [d.sample ? "This is made-up sample data. Add your own log to replace it." : `Read ${plural(d.rows, "row")} from ${d.name}.`];
  notes.push(m.source === "sample" ? "The model learned from sample processes, so check its calls on real work."
    : `The model learned from ${plural(m.processes, "past process", "past processes")}` + (m.accuracy ? ` and got ${m.accuracy.correct} of ${m.accuracy.total} right in a held-back test.` : "."));
  if (d.dropped_rows) notes.push(`Left out ${plural(d.dropped_rows, "unreadable row")}.`);
  if (d.skipped_processes) notes.push(`Left out ${plural(d.skipped_processes, "process", "processes")} with only one row.`);
  $("context").textContent = notes.join(" ");

  const figs = [["Stuck", pct(s.stuck_rate)], ["Delayed", s.counts.delayed], ["Failed", s.counts.failed], ["On track", s.counts.success]];
  $("figures").replaceChildren(...figs.map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v.toLocaleString("en") }))));
  $("steps-legend").replaceChildren(...["delayed", "failed"].map((k) => el("span", {}, el("span", { className: "key " + k }), STATUS[k])));
}

// ---------- the step line
function renderSteps() {
  const box = $("stepline"), steps = data.summary.steps, n = steps.length;
  const W = Math.max(box.parentElement.clientWidth, n * 30), H = 210, base = 162, pad = 18;
  const r = Math.min(15, (W / n) * 0.36), gap = (W - 2 * pad) / (n - 1);
  const totals = steps.map((s) => s.delayed + s.failed), max = Math.max(1, ...totals);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "group", "aria-label": "Stuck processes at each step. Choose a step to filter the list." });
  root.style.width = W + "px";
  root.append(svg("line", { x1: pad, x2: W - pad, y1: base, y2: base, stroke: COLOR.line, "stroke-width": 4 }));
  steps.forEach((s, i) => {
    const x = pad + i * gap, total = totals[i], bar = Math.min(26, gap * 0.5);
    const g = svg("g", { class: "step" + (view.step !== null && view.step !== s.step ? " dim" : ""), tabindex: 0, role: "button",
      "aria-pressed": view.step === s.step, "aria-label": `Step ${s.step}: ${s.delayed} delayed, ${s.failed} failed` });
    g.append(svg("rect", { x: x - gap / 2, y: 0, width: gap, height: H, fill: "transparent" }));
    let y = base - r - 6;
    const scale = (y - 24) / max;
    for (const k of ["delayed", "failed"]) {
      if (!s[k]) continue;
      const h = Math.max(3, s[k] * scale - 2);
      y -= h;
      g.append(svg("rect", { x: x - bar / 2, y, width: bar, height: h, rx: 2, fill: COLOR[k] }));
      y -= 2;
    }
    if (total) g.append(svg("text", { x, y: y - 5, "text-anchor": "middle", class: "strong" }, total));
    g.append(svg("circle", { class: "node", cx: x, cy: base, r, fill: COLOR.surface, stroke: total ? (total === max ? COLOR.failed : COLOR.muted) : COLOR.success, "stroke-width": 2.5 }));
    g.append(svg("text", { x, y: base + r + 18, "text-anchor": "middle" }, s.step));
    const pick = () => {
      view.step = view.step === s.step ? null : s.step;
      if (view.step !== null && (view.filter === "success" || view.filter === "all")) view.filter = "stuck";
      view.page = 0; renderSteps(); renderList();
      $("stepline").querySelectorAll(".step")[i].focus({ preventScroll: true });
    };
    const tip = () => { const b = g.lastChild.getBoundingClientRect(); showTip(b.left, b.top - 60, total ? plural(total, "stuck process", "stuck processes") : "Nothing stuck", `Step ${s.step}: ${s.delayed} delayed, ${s.failed} failed`); };
    g.addEventListener("click", pick);
    g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    g.addEventListener("pointerenter", tip); g.addEventListener("pointerleave", hideTip);
    g.addEventListener("focus", () => { if (g.matches(":focus-visible")) tip(); }); g.addEventListener("blur", hideTip);
    root.append(g);
  });
  box.replaceChildren(root);
}

// ---------- the list
function matches(p) {
  if (view.filter === "stuck" ? p.status === "success" : view.filter !== "all" && p.status !== view.filter) return false;
  if (view.step !== null && p.bottleneck !== view.step) return false;
  return p.id.toLowerCase().includes(view.query);
}
function renderList() {
  const rows = data.processes.filter(matches), pages = Math.max(1, Math.ceil(rows.length / PAGE));
  view.page = Math.min(view.page, pages - 1);
  const start = view.page * PAGE, shown = rows.slice(start, start + PAGE);
  $("th-time").textContent = `Time stuck (${data.settings.time_unit})`;
  $("seg").replaceChildren(...FILTERS.map(([k, label]) => {
    const b = el("button", { type: "button", textContent: label });
    b.setAttribute("aria-pressed", view.filter === k);
    b.onclick = () => { view.filter = k; if (k === "success" || k === "all") view.step = null; view.page = 0; renderSteps(); renderList(); [...$("seg").children].find((x) => x.textContent === label).focus(); };
    return b;
  }));
  $("step-chip").hidden = view.step === null;
  $("step-chip").textContent = `Step ${view.step} only. Clear`;
  const none = () => el("span", { className: "none", textContent: "–" });
  $("table").tBodies[0].replaceChildren(...(shown.length ? shown.map((p) => {
    const row = el("tr", { className: p.id === view.selected ? "on" : "" },
      el("td", {}, el("button", { type: "button", className: "row-btn", textContent: p.id, title: p.id, ariaLabel: `Show process ${p.id}` })),
      el("td", {}, el("span", { className: "key " + p.status }), STATUS[p.status]),
      el("td", { className: "n" }, p.bottleneck === null ? none() : `Step ${p.bottleneck}`),
      el("td", { className: "n" }, p.time_stuck === null ? none() : num(p.time_stuck)),
      el("td", { className: "n opt" }, num(p.total_time)));
    row.onclick = () => select(p.id, true);
    return row;
  }) : [el("tr", {}, el("td", { colSpan: 5, className: "empty", textContent: view.query ? "No process matches that search in this view." : view.filter === "stuck" && view.step === null ? "Nothing is stuck." : "No processes in this view." }))]));
  $("page-info").textContent = rows.length ? `${start + 1} to ${start + shown.length} of ${rows.length.toLocaleString("en")}` : "";
  $("prev").disabled = view.page === 0;
  $("next").disabled = view.page >= pages - 1;
}

// ---------- one process
async function select(id, byUser) {
  view.selected = id;
  if (byUser) {
    renderList();
    const button = [...document.querySelectorAll(".row-btn")].find((b) => b.textContent === id);
    if (button) button.focus({ preventScroll: true });
  }
  try {
    const result = await api("/api/process?id=" + encodeURIComponent(id));
    if (view.selected !== id) return; // a later click won
    trace = result;
    renderTrace();
    if (byUser && innerWidth <= 1000) $("trace").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth" });
  } catch (e) {
    if (view.selected !== id) return;
    trace = null;
    $("h-trace").textContent = `Process ${id}`; $("tr-lead").textContent = e.message;
    for (const x of ["tr-chart", "tr-table", "tr-facts"]) $(x).replaceChildren();
  }
}
function renderTrace() {
  if (!trace) return;
  const p = data.processes.find((x) => x.id === view.selected);
  if (!p) return;
  $("h-trace").textContent = `Process ${p.id}`; $("h-trace").title = p.id;
  $("tr-lead").textContent = p.status === "success" ? "On track. No bottleneck."
    : p.bottleneck === null ? `${STATUS[p.status]}. No single step stands out as the cause.`
    : `${STATUS[p.status]}. Held at step ${p.bottleneck} for ${duration(p.time_stuck)}.`;
  $("tr-facts").replaceChildren(...[["Model confidence", pct(p.confidence)], ["Moves backward", trace.backward_moves], ["Total time", duration(p.total_time)]]
    .map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }))));
  $("tr-table").replaceChildren(simpleTable([`Time (${data.settings.time_unit})`, "Step"], trace.points.map(([t, s]) => [num(t), s.toFixed(1)])));

  const box = $("tr-chart");
  if (box.hidden) return;
  const { max_steps: maxStep, time_threshold: limit, time_unit: unit } = data.settings;
  const W = box.clientWidth, H = 236, L = 30, R = 10, T = 18, B = H - 38;
  const times = trace.points.map((q) => q[0]), t0 = Math.min(...times), end = Math.max(...times);
  const origin = t0 >= 0 && t0 < (end - t0) ? 0 : t0; // start at zero unless the log starts much later
  const span = Math.max(end - origin, 1e-9) * 1.03;
  const X = (t) => L + ((t - origin) / span) * (W - L - R), Y = (s) => B - (s / maxStep) * (B - T);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, tabindex: 0, role: "img", "aria-label": `Step reached over time for process ${p.id}. ${$("tr-lead").textContent}` });
  const every = Math.ceil(maxStep / 5);
  for (let s = 0; s <= maxStep; s += every) root.append(svg("line", { x1: L, x2: W - R, y1: Y(s), y2: Y(s), stroke: COLOR.grid }), svg("text", { x: L - 8, y: Y(s) + 4, "text-anchor": "end" }, s));
  for (const t of niceTicks(span, W < 420 ? 4 : 6)) root.append(svg("text", { x: X(origin + t), y: B + 18, "text-anchor": "middle" }, num(origin + t)));
  root.append(svg("text", { x: L - 8, y: 8, "text-anchor": "start" }, "Step"), svg("text", { x: W - R, y: H - 4, "text-anchor": "end" }, `Time (${unit})`));
  if (trace.window && p.bottleneck !== null) {
    const [a, b] = trace.window.map(X);
    root.append(svg("rect", { x: a, y: T, width: Math.max(2, b - a), height: B - T, fill: COLOR[p.status], opacity: 0.16 }));
    const mid = Math.max(L + 50, Math.min(W - R - 50, (a + b) / 2)), low = p.bottleneck > maxStep / 2;
    root.append(svg("text", { x: mid, y: low ? B - 10 : T + 16, "text-anchor": "middle", class: "strong" }, `Step ${p.bottleneck}, ${duration(p.time_stuck)}`));
  }
  if (origin === 0 && limit <= span) root.append(svg("line", { x1: X(limit), x2: X(limit), y1: T, y2: B, stroke: COLOR.muted, "stroke-dasharray": "4 4" }), svg("text", { x: X(limit) - 4, y: 8, "text-anchor": "end" }, `Limit ${num(limit)}`));
  const pts = trace.points.map(([t, s]) => ({ x: X(t), y: Y(s), t, s }));
  root.append(svg("polyline", { points: pts.map((q) => `${q.x},${q.y}`).join(" "), fill: "none", stroke: COLOR.success, "stroke-width": 2, "stroke-linejoin": "round" }));
  if (pts.length <= 60) for (const q of pts) root.append(svg("circle", { cx: q.x, cy: q.y, r: 3.5, fill: COLOR.success, stroke: COLOR.surface, "stroke-width": 1.5 }));
  crosshair(root, pts, T, B, (q) => [`Step ${q.s.toFixed(1)}`, `at ${duration(q.t)}`]);
  box.replaceChildren(root);
}

// ---------- the forecast
function renderForecast() {
  const f = data.forecast, box = $("fc-chart");
  $("fc-toggle").hidden = !f.history.length;
  $("fc-check").textContent = "";
  $("fc-clear").hidden = f.simulated || !f.days;
  if (!f.next) {
    const left = f.needed - f.days;
    $("fc-lead").textContent = `${f.days} of ${f.needed} days saved. The forecast starts after ${left} more. Add a log for each day, or add your daily history as a file.`;
  } else {
    const worst = f.next.reduce((a, b) => (b[1] > a[1] ? b : a)), over = f.next.filter((d) => d[1] > f.alert_rate).length;
    $("fc-lead").textContent = `Expected to peak at ${pct(worst[1])} stuck on ${longDay(worst[0])}, ` + (over ? `with ${plural(over, "day")} over the ${pct(f.alert_rate)} limit.` : `under the ${pct(f.alert_rate)} limit all week.`);
    const c = f.check, better = c.model_error < c.average_error;
    $("fc-check").textContent = (f.simulated ? "The history here is simulated. " : f.filled ? `Filled in ${plural(f.filled, "missing day")}. ` : "") +
      `Over the last ${plural(c.days, "day")}, forecasts were off by ${(c.model_error * 100).toFixed(1)} points on average. ` +
      (better ? `A plain 7-day average was off by ${(c.average_error * 100).toFixed(1)}.` : `A plain 7-day average did as well or better (${(c.average_error * 100).toFixed(1)}), so don't rely on this forecast yet.`);
  }
  if (!f.history.length) { box.replaceChildren(); $("fc-table").replaceChildren(); return; }
  const next = f.next || [];
  $("fc-table").replaceChildren(simpleTable(["Day", "Stuck", ""], [...next.map((d) => [longDay(d[0]), pct(d[1]), "Forecast"]), ...[...f.history].reverse().map((d) => [longDay(d[0]), pct(d[1]), "Recorded"])]));
  if (box.hidden) return;
  const W = box.clientWidth, H = 190, L = 38, R = 12, T = 22, B = H - 26;
  const all = [...f.history.map((d) => ({ day: d[0], v: d[1], kind: "Recorded" })), ...next.map((d) => ({ day: d[0], v: d[1], kind: "Forecast" }))];
  const max = Math.min(1, Math.max(0.2, ...all.map((d) => d.v)) * 1.1);
  const X = (i) => L + (all.length === 1 ? 0.5 : i / (all.length - 1)) * (W - L - R), Y = (v) => B - (v / max) * (B - T);
  all.forEach((d, i) => { d.x = X(i); d.y = Y(d.v); });
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, tabindex: 0, role: "img", "aria-label": "Share of processes stuck per day. " + $("fc-lead").textContent });
  for (const v of niceTicks(max, 3)) root.append(svg("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: COLOR.grid }), svg("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, pct(v)));
  const cut = f.history.length;
  if (next.length) {
    root.append(svg("rect", { x: X(cut - 1), y: T, width: W - R - X(cut - 1), height: B - T, fill: COLOR.success, opacity: 0.08 }));
    root.append(svg("text", { x: (X(cut - 1) + W - R) / 2, y: 12, "text-anchor": "middle", class: "strong" }, "Forecast"));
  }
  root.append(svg("line", { x1: L, x2: W - R, y1: Y(f.alert_rate), y2: Y(f.alert_rate), stroke: COLOR.failed, "stroke-width": 1.5 }), svg("text", { x: L + 2, y: 12, "text-anchor": "start" }, `Red line: ${pct(f.alert_rate)} limit`));
  const path = (list) => list.map((d) => `${d.x},${d.y}`).join(" ");
  root.append(svg("polyline", { points: path(all.slice(0, cut)), fill: "none", stroke: COLOR.muted, "stroke-width": 2, "stroke-linejoin": "round" }));
  if (next.length) root.append(svg("polyline", { points: path(all.slice(cut - 1)), fill: "none", stroke: COLOR.success, "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-dasharray": "6 4" }));
  if (cut === 1) root.append(svg("circle", { cx: all[0].x, cy: all[0].y, r: 4, fill: COLOR.muted }));
  const marks = new Set(all.length < 3 ? all.map((_, i) => i) : [0, next.length ? cut - 1 : Math.floor(all.length / 2), all.length - 1]);
  for (const i of marks) root.append(svg("text", { x: all[i].x, y: H - 6, "text-anchor": all.length === 1 ? "middle" : i === 0 ? "start" : i === all.length - 1 ? "end" : "middle" }, shortDay(all[i].day)));
  crosshair(root, all, T, B, (d) => [`${pct(d.v)} stuck`, `${longDay(d.day)}, ${d.kind.toLowerCase()}`]);
  box.replaceChildren(root);
}

// ---------- loading and wiring
function draw() { renderSteps(); renderForecast(); renderTrace(); }
function show(next) {
  data = next;
  Object.assign(view, { filter: data.summary.stuck ? "stuck" : "all", step: null, query: "", page: 0 });
  $("search").value = "";
  $("fatal").hidden = true; $("content").hidden = false;
  if (!data.processes.some((p) => p.id === view.selected) || !trace) view.selected = null;
  view.selected = data.processes[0].id;
  renderLead(); renderList(); draw();
  select(view.selected);
}
async function busy(work) {
  $("main").setAttribute("aria-busy", "true"); $("to-sample").disabled = true;
  try { return await work(); } finally { $("main").setAttribute("aria-busy", "false"); $("to-sample").disabled = false; }
}
function fail(e) {
  $("fatal").textContent = e.message; $("fatal").hidden = false;
  if (!data) $("finding").textContent = "The dashboard could not load";
}

function toggle(button, chart, table, redraw) {
  $(button).onclick = () => {
    const open = $(table).hidden;
    $(table).hidden = !open; $(chart).hidden = open;
    $(button).textContent = open ? "Show chart" : "Show table";
    $(button).setAttribute("aria-expanded", open);
    redraw();
  };
}
toggle("tr-toggle", "tr-chart", "tr-table", renderTrace);
toggle("fc-toggle", "fc-chart", "fc-table", renderForecast);

$("search").oninput = (e) => { view.query = e.target.value.trim().toLowerCase(); view.page = 0; renderList(); };
$("prev").onclick = () => { view.page--; renderList(); };
$("next").onclick = () => { view.page++; renderList(); };
$("step-chip").onclick = () => { view.step = null; view.page = 0; renderSteps(); renderList(); $("search").focus(); };
$("to-sample").onclick = () => busy(() => api("/api/sample", { method: "POST" })).then(show).catch(fail);

$("fc-clear").onclick = () => {
  if (!confirm(`Delete all ${plural(data.forecast.days, "saved day")} of history? This can't be undone.`)) return;
  busy(() => api("/api/history", { method: "DELETE" })).then((next) => { data = next; renderForecast(); $("open-add").focus(); }).catch(fail);
};

const form = $("add-form"), dialog = $("add");
const KINDS = {
  logs: ["Check log", "The share of stuck processes is saved under this date to build your forecast. Uploading the same date again replaces it."],
  train: ["Teach the model", "Needs at least 10 finished processes. Stays in use until you restart the server or load new sample data."],
  history: ["Add history", "Adds to your saved history. Dates already saved are replaced."],
};
function syncForm() {
  const kind = form.elements.kind.value;
  $("log-fields").hidden = kind === "history";
  $("day-field").hidden = kind !== "logs";
  [$("add-submit").textContent, $("add-note").textContent] = KINDS[kind];
  $("add-error").hidden = true;
}
form.querySelectorAll("[name=kind]").forEach((r) => (r.onchange = syncForm));
$("open-add").onclick = () => {
  const now = new Date();
  form.elements.day.value = new Date(now - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  if (data) for (const k of ["max_steps", "time_threshold", "time_unit"]) form.elements[k].value = data.settings[k];
  syncForm(); dialog.showModal();
};
$("add-cancel").onclick = () => dialog.close();
form.onsubmit = async (e) => {
  e.preventDefault();
  const kind = form.elements.kind.value, error = (m) => { $("add-error").textContent = m; $("add-error").hidden = false; };
  $("add-error").hidden = true;
  const file = form.elements.file.files[0];
  if (!file) return error("Choose a file first.");
  const fields = { logs: ["day", "max_steps", "time_threshold", "time_unit"], train: ["max_steps", "time_threshold", "time_unit"], history: [] }[kind];
  if (fields.length) {
    const wrong = fields.map((n) => form.elements[n]).find((i) => !i.checkValidity());
    if (wrong) { wrong.focus(); return error({ day: "Choose the date of this log.", max_steps: "The last step must be a whole number from 5 to 30.", time_threshold: "The time limit must be 1 or more." }[wrong.name]); }
  }
  const body = new FormData();
  body.append("file", file);
  for (const k of fields) body.append(k, form.elements[k].value);
  const button = $("add-submit"), label = button.textContent;
  button.disabled = true; button.textContent = "Working";
  try {
    show(await busy(() => api("/api/" + kind, { method: "POST", body })));
    form.elements.file.value = ""; dialog.close();
  } catch (err) { error(err.message); } finally { button.disabled = false; button.textContent = label; }
};

let width = 0;
new ResizeObserver(() => { if (data && innerWidth !== width) { width = innerWidth; draw(); } }).observe(document.body);
busy(() => api("/api/state")).then(show).catch(fail);
