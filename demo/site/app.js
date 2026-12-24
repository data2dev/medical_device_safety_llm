const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
};
const svg = (tag, attrs = {}, ...kids) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  n.append(...kids);
  return n;
};
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const utc = (iso) => new Date(`${iso.length === 7 ? `${iso}-01` : iso}T00:00:00Z`);
const monthName = (iso) => utc(iso).toLocaleDateString("en-US", { month: "long", year: "numeric", timeZone: "UTC" });
const dayName = (iso) => utc(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });

const site = await fetch("data/site.json").then((r) => r.json());
const className = Object.fromEntries(site.classes.map((c) => [c.id, c.name]));
const reportLink = (key, text = `Report ${key}`) =>
  el("a", { href: site.report_url.replace("{key}", key), target: "_blank", rel: "noopener", textContent: text });

/* ---- tabs ---- */
const tabs = ["search", "answers", "trends", "results"];
function openTab(name, focus = false) {
  for (const t of tabs) {
    const on = t === name;
    $(`view-${t}`).hidden = !on;
    $(`tab-${t}`).setAttribute("aria-selected", on);
    $(`tab-${t}`).tabIndex = on ? 0 : -1;
  }
  if (focus) $(`tab-${name}`).focus();
  if (name === "trends") drawChart(); // its width is only known once the tab is visible
  if (location.hash.slice(1) !== name) history.replaceState(null, "", `#${name}`);
}
tabs.forEach((t, i) => {
  $(`tab-${t}`).onclick = () => openTab(t);
  $(`tab-${t}`).onkeydown = (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) openTab(tabs[(i + step + tabs.length) % tabs.length], true);
  };
});
const fromHash = () => openTab(tabs.includes(location.hash.slice(1)) ? location.hash.slice(1) : "search");
window.addEventListener("hashchange", fromHash);

/* ---- search ---- */
const examples = [
  ["Retainer ring was missing from the pump", 0],
  ["Pacemaker went into Safety Mode and had to be replaced", 1],
  ["Patient could not turn off MRI mode and lost pain relief", 2],
];
$("n-reports").textContent = site.search.reports.toLocaleString("en-US");
site.groups.forEach((g, i) => $("f-group").append(el("option", { value: i, textContent: g.name })));
for (const [text, group] of examples) {
  $("examples").append(el("button", {
    type: "button", textContent: text,
    onclick: () => { $("query").value = text; $("f-group").value = group; $("search-form").requestSubmit(); },
  }));
}
$("query").placeholder = examples[0][0];

function showHits(hits) {
  $("hits").replaceChildren(...hits.map((h, n) => {
    const clip = h.text.length > 500;
    const notes = [];
    if (h.label >= 0) notes.push(`Failure mode, labeled by a language model: ${site.classes[h.label].name}`);
    if (h.same > 1) notes.push(`${h.same} reports in the sample have this text, apart from numbers`);
    const facts = [`${h.brand || "Device"} ${h.model}`.trim(), h.type || "Type not given", `received ${dayName(h.date)}`];
    const body = el("p", { className: "narrative", textContent: clip ? `${h.text.slice(0, 500)}…` : h.text });
    const card = el("article", {},
      el("h3", {}, `${n + 1}. `, reportLink(h.key)),
      el("p", { className: "note", textContent: facts.join(" · ") }), body);
    if (clip) {
      card.append(el("details", {
        ontoggle: (e) => { body.textContent = e.target.open ? h.text : `${h.text.slice(0, 500)}…`; },
      }, el("summary", { textContent: "Full text" })));
    }
    if (notes.length) card.append(el("p", { className: "note", textContent: notes.join(" · ") }));
    return card;
  }));
}

let worker;
function finish(text) {
  $("status").textContent = text;
  $("go").disabled = false;
}
$("search-form").onsubmit = (e) => {
  e.preventDefault();
  const query = $("query").value.trim();
  if (query.length < 3 || $("go").disabled) return;
  $("go").disabled = true;
  $("hits").replaceChildren();
  $("status").textContent = "Starting…";
  if (!worker) {
    worker = new Worker("worker.js", { type: "module" });
    worker.onerror = () => { worker = null; finish("Search could not start in this browser. Try a current version of Chrome, Edge, Firefox or Safari."); };
    worker.onmessage = ({ data }) => {
      if (data.type === "status") $("status").textContent = data.text;
      if (data.type === "error") finish(`Search did not finish. Check your connection and try again. (${data.text})`);
      if (data.type === "hits") {
        showHits(data.hits);
        finish(data.hits.length
          ? "Closest matches first. How many there are says nothing about how common a problem is."
          : "No reports match these filters. Remove one and search again.");
      }
    };
  }
  worker.postMessage({
    cfg: site.search, query, group: $("f-group").value, type: $("f-type").value,
    contains: $("f-contains").value, k: 10,
  });
};

/* ---- cited answers ---- */
site.answers.forEach((a, i) => $("question").append(el("option", { value: i, textContent: a.question })));
function showAnswer() {
  const a = site.answers[$("question").value];
  const out = [];
  if (!a.found) out.push(el("p", { className: "statement", textContent: a.message }));
  for (const s of a.statements) {
    out.push(el("p", { className: "statement", textContent: s.text }));
    for (const c of s.citations) {
      out.push(el("blockquote", {}, `“${c.quote}”`, el("br"), reportLink(c.mdr_report_key)));
    }
  }
  if (a.missing) out.push(el("p", { className: "note", textContent: `Not covered by these reports: ${a.missing}` }));
  out.push(el("p", { className: "note", textContent: `Based on the ${a.retrieved} closest of 432,261 reports. A real quote does not prove the sentence above it, so read the quote.` }));
  $("answer").replaceChildren(...out);
}
$("question").onchange = showAnswer;
showAnswer();

/* ---- trends ---- */
site.groups.forEach((g) => $("t-group").append(el("option", { value: g.id, textContent: g.name })));
site.classes.forEach((c) => $("t-mode").append(el("option", { value: c.id, textContent: c.name })));
Object.entries(site.trends).forEach(([id, s]) => $("t-source").append(el("option", { value: id, textContent: s.name })));

const tip = $("tip");
function showTip(text, x, y) {
  tip.textContent = text;
  tip.hidden = false;
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(x + 14, innerWidth - width - 8)}px`;
  tip.style.top = `${Math.max(8, y - height - 12)}px`;
}

function niceTop(v) {
  return [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1].find((t) => t >= v) ?? 1;
}

function trendChart(d, recall, big) {
  const W = big ? Math.max(300, $("t-chart").clientWidth || 920) : 200;
  const H = big ? (W < 600 ? 240 : 320) : 70;
  const m = big ? { l: 44, r: 16, t: 22, b: 26 } : { l: 2, r: 2, t: 8, b: 4 };
  const start = +utc(d.month[0]), end = +utc(d.month.at(-1));
  const x = (t) => m.l + ((t - start) / (end - start)) * (W - m.l - m.r);
  const top = niceTop(Math.max(...(big ? d.high : d.share)));
  const y = (v) => H - m.b - (v / top) * (H - m.t - m.b);
  const xs = d.month.map((mo) => x(+utc(mo)));
  const line = (vals) => vals.map((v, i) => `${xs[i].toFixed(1)},${y(v).toFixed(1)}`);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": !big });
  if (big) {
    root.setAttribute("role", "img");
    root.setAttribute("aria-label", "Monthly share of reports; the numbers are in the table below");
    for (let i = 0; i <= 4; i++) {
      const v = (top * i) / 4;
      root.append(svg("line", { class: "grid", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
      const t = svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" });
      t.textContent = pct(v, Number.isInteger(+(100 * v).toFixed(6)) ? 0 : 1);
      root.append(t);
    }
    d.month.forEach((mo, i) => {
      if (!mo.endsWith("-01")) return;
      const t = svg("text", { x: xs[i], y: H - 6, "text-anchor": "middle" });
      t.textContent = mo.slice(0, 4);
      root.append(t);
    });
    root.append(svg("polygon", { class: "band", points: [...line(d.high), ...line(d.low).reverse()].join(" ") }));
  }
  const rx = x(+utc(recall));
  root.append(svg("line", { class: "recall", x1: rx, x2: rx, y1: 2, y2: H - m.b }));
  if (big) {
    const t = svg("text", { x: rx + 6, y: 12 });
    t.textContent = `Recall, ${dayName(recall)}`;
    root.append(t);
  }
  root.append(svg("polyline", { class: "trend", points: line(d.share).join(" ") }));
  d.alarm.forEach((on, i) => {
    if (!on) return;
    const s = big ? 8 : 6, cx = xs[i], cy = y(d.share[i]);
    root.append(svg("path", { class: "alarm", d: `M${cx},${cy - s}l${s},${1.7 * s}h${-2 * s}z` }));
  });
  if (big) {
    const cross = svg("line", { class: "cross", y1: m.t, y2: H - m.b, visibility: "hidden" });
    const dot = svg("circle", { class: "dot", r: 5, visibility: "hidden" });
    root.append(cross, dot);
    root.onpointermove = (e) => {
      const box = root.getBoundingClientRect();
      const at = ((e.clientX - box.left) / box.width) * W;
      const i = xs.reduce((b, v, j) => (Math.abs(v - at) < Math.abs(xs[b] - at) ? j : b), 0);
      cross.setAttribute("x1", xs[i]); cross.setAttribute("x2", xs[i]);
      dot.setAttribute("cx", xs[i]); dot.setAttribute("cy", y(d.share[i]));
      for (const n of [cross, dot]) n.setAttribute("visibility", "visible");
      showTip(`${monthName(d.month[i])}\n${pct(d.share[i], 1)} (95% interval ${pct(d.low[i])} to ${pct(d.high[i])})\n${d.n[i].toLocaleString("en-US")} of ${d.labeled[i].toLocaleString("en-US")} labeled reports${d.alarm[i] ? "\nAlarm" : ""}`, e.clientX, e.clientY);
    };
    root.onpointerleave = () => {
      tip.hidden = true;
      for (const n of [cross, dot]) n.setAttribute("visibility", "hidden");
    };
  }
  return root;
}

// From results/trends/minimed_sensitivity.json (see the README's trend section).
const miniMedNote = {
  llm: " These labels use today's report texts, which include findings added later. On the text the FDA had at the end of each month, the alarm comes in August 2019, 82 days before the recall.",
  codes: " Reporters changed their codes in July 2018, inside the baseline year, which hides a later rise. With a baseline that starts after the change, the codes do raise an alarm in July or August 2019.",
};

let drawChart = () => {};
window.addEventListener("resize", () => drawChart());

function showTrends(resetMode) {
  const group = $("t-group").value;
  const source = site.trends[$("t-source").value];
  const check = source.recalls[group];
  if (resetMode) $("t-mode").value = check.recall_mode;
  const mode = $("t-mode").value;
  const d = source.series[group][mode];
  const name = className[check.recall_mode];
  const others = check.other_modes_alarmed_before_recall.map((c) => className[c]);
  $("t-finding").textContent = (check.first_alarm_before_recall
    ? `Yes. ${name}, the failure mode behind this recall, raised an alarm in ${monthName(check.first_alarm_before_recall)}, ${check.lead_days} days before the recall.`
    : `No. ${name}, the failure mode behind this recall, raised no alarm before it.`)
    + (others.length ? ` Other alarms before the recall: ${others.join("; ")}.` : "")
    + (group === "minimed600" ? miniMedNote[$("t-source").value] : "");
  $("t-title").textContent = `${className[mode]}: share of each month's reports`;
  drawChart = () => $("t-chart").replaceChildren(trendChart(d, check.recall_date, true));
  drawChart();
  $("t-legend").textContent = `Triangle: alarm. Shaded: 95% interval. The alarm rule (CUSUM, limit ${site.rule.limit}) compares each month with the first ${site.rule.baseline_months} months. Across the three recalls, it warned early once with the language-model labels and never with the reporters' codes.`;
  $("t-table").replaceChildren(el("table", {},
    el("thead", {}, el("tr", {}, ...["Month", "Reports", "Labeled", "Share", "95% interval", "Alarm"].map((h, i) =>
      el("th", { textContent: h, className: i && i < 4 ? "num" : "" })))),
    el("tbody", {}, ...d.month.map((mo, i) => el("tr", {},
      el("td", { textContent: monthName(mo) }),
      el("td", { className: "num", textContent: d.n[i].toLocaleString("en-US") }),
      el("td", { className: "num", textContent: d.labeled[i].toLocaleString("en-US") }),
      el("td", { className: "num", textContent: pct(d.share[i], 1) }),
      el("td", { textContent: `${pct(d.low[i])} to ${pct(d.high[i])}` }),
      el("td", { textContent: d.alarm[i] ? "Alarm" : "" }))))));
  $("t-small").replaceChildren(...site.classes.map((c) => {
    const b = el("button", {
      type: "button",
      onclick: () => { $("t-mode").value = c.id; showTrends(false); $("t-title").scrollIntoView({ block: "center" }); },
    }, c.name, el("div", { className: "chart" }, trendChart(source.series[group][c.id], check.recall_date, false)));
    b.setAttribute("aria-pressed", c.id === mode);
    return b;
  }));
}
$("t-group").onchange = () => showTrends(true);
$("t-source").onchange = () => showTrends(false);
$("t-mode").onchange = () => showTrends(false);
showTrends(true);

/* ---- method scores ---- */
function interval(r) {
  const x = (v) => 240 * v;
  return svg("svg", { viewBox: "0 0 240 18", preserveAspectRatio: "none", "aria-hidden": true },
    svg("line", { class: "grid", x1: 0, x2: 240, y1: 9, y2: 9 }),
    svg("line", { x1: x(r.low), x2: x(r.high), y1: 9, y2: 9, stroke: "var(--series)", "stroke-width": 2 }),
    svg("circle", { class: "dot", cx: x(r.f1), cy: 9, r: 5 }));
}
$("r-table").append(
  el("thead", {}, el("tr", {},
    ...[["Method"], ["Macro-F1", "num"], ["0 to 1, with 95% interval", "ci"], ["Accuracy", "num"], ["List price per 1,000 reports", "num"]]
      .map(([textContent, className = ""]) => el("th", { textContent, className })))),
  el("tbody", {}, ...site.results.map((r) => el("tr", {},
    el("td", { textContent: r.name }),
    el("td", { className: "num", textContent: r.f1.toFixed(2) }),
    el("td", { className: "ci", title: `${r.low.toFixed(2)} to ${r.high.toFixed(2)}` }, interval(r)),
    el("td", { className: "num", textContent: r.accuracy.toFixed(2) }),
    el("td", { className: "num", textContent: r.price ? `$${r.price.toFixed(2)}` : "none" })))));

fromHash();
