// Second Opinion demo website: plain JavaScript, no libraries, nothing from the internet.
const $ = id => document.getElementById(id);
const q = encodeURIComponent;
let models = [];
let stem = null;
let timer = null;

function show(text) { $("msg").textContent = text || ""; }

// Escape text before it goes into HTML.
function esc(text) {
  return String(text).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
}

// Call the local API; show "Working..." and any error message from the server.
async function api(url, options) {
  show("Working... (the first use of a model builds its retrieval index; on CPU this can take a few minutes)");
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({detail: response.statusText}));
  if (!response.ok) { show(body.detail); throw new Error(body.detail); }
  show("");
  return body;
}

// ---- Tabs ----
document.querySelectorAll("nav button").forEach(button => button.onclick = () => {
  document.querySelectorAll("nav button, section").forEach(e => e.classList.remove("on"));
  button.classList.add("on");
  $(button.dataset.s).classList.add("on");
  if (button.dataset.s === "s2") loadTriage();
  if (button.dataset.s === "s3") loadGrid();
});

// ---- Screen 1: one case ----
async function init() {
  const data = await api("/api/models");
  models = data.models;
  if (!models.length) {
    show("No finished run in " + data.data_dir + " (a run needs <run>.pth and <run>_probs.npz in models/). Screen 3 may still work.");
    return;
  }
  $("model").innerHTML = models.map(m => `<option value="${esc(m.stem)}">${esc(m.model)} on ${esc(m.dataset)}, seed ${m.seed}${m.images_here ? "" : " (images not on this laptop)"}</option>`).join("");
  $("model").onchange = () => {
    stem = $("model").value;
    loadStrip();
    if ($("s2").classList.contains("on")) loadTriage();
  };
  stem = models[0].stem;
  loadStrip();
}

async function loadStrip() {
  $("strip").innerHTML = "";
  $("result").innerHTML = "";
  const m = models.find(x => x.stem === stem);
  if (!m.images_here) { show(`The ${m.dataset} images are not on this laptop, so Screen 1 cannot run this model.`); return; }
  const c = await api("/api/cases?stem=" + q(stem));
  const thumb = t => `<img class="thumb" src="${t.image}" data-i="${t.index}" title="test #${t.index}">`;
  $("strip").innerHTML = c.strip.map(thumb).join("") +
    (c.disagree ? `<p class="note">Neighbours disagree: ${thumb(c.disagree)} ${esc(c.disagree.note)}</p>`
                : `<p class="note">${esc(c.no_disagree_note)}</p>`);
  $("strip").querySelectorAll("img").forEach(img => img.onclick = () => predict(`/api/predict?stem=${q(stem)}&test=${img.dataset.i}`));
}

$("upload").onchange = () => {
  const file = $("upload").files[0];
  if (file && stem) predict("/api/predict?stem=" + q(stem), {method: "POST", body: file});
};

async function predict(url, options) {
  const p = await api(url, options);
  const cls = p.verdict === "AUTO-REPORT" ? "auto" : "defer";
  $("result").innerHTML = `
    <div class="banner ${cls}">${esc(p.verdict)} <span class="note">(the model's own rule, provisional threshold; not a diagnosis)</span><br><span style="font-weight:normal">${esc(p.reason)}</span></div>
    <div class="row">
      <div class="card"><img class="big" src="${p.image}"><br>Model answer: <b>${esc(p.label)}</b><br>Confidence (softmax margin, not calibrated): ${p.confidence.toFixed(2)}${p.true_label ? `<br>True label: ${esc(p.true_label)}` : ""}</div>
      <div class="card"><b>The 5 most similar training cases</b> (${p.agree} of 5 share the model's answer)
        <div class="row">${p.neighbours.map((n, i) => `<div class="nb" data-n="${i}"><img class="px" src="${n.image}"><br><span class="${n.agrees ? "yes" : "no"}">${esc(n.label)}</span></div>`).join("")}</div>
        <div id="nbbig" class="note">Click a case to enlarge it.</div></div>
      <div class="card"><img class="big" src="${p.gradcam}"><br>Grad-CAM for "${esc(p.label)}"<br><span class="note">Where the class score is most sensitive. Not proof of the model's reasoning.</span></div>
    </div>
    <p class="note">${esc(p.world)}</p>`;
  $("result").querySelectorAll(".nb").forEach(d => d.onclick = () => {
    const n = p.neighbours[d.dataset.n];
    $("nbbig").innerHTML = `<img class="big" src="${n.image}"><br>Training case #${n.index}, true label <b>${esc(n.label)}</b>, distance ${n.distance}. Similar, not a cause.`;
  });
}

// ---- Screen 2: triage worklist (synthetic simulation, played step by step) ----
async function loadTriage() {
  if (!stem) return;
  const t = await api("/api/triage?stem=" + q(stem));
  clearInterval(timer);
  $("triagenote").textContent = `Synthetic simulation. Real part: this model's softmax margins on the first ${t.n} test images. Simulated part: two cases arrive per step and one is read per step. Urgency = 1 - margin (unsure cases first); urgent (bold) = urgency of at least ${t.urgent_threshold}. Ageing rule: a case that has waited ${t.max_wait} steps goes to the front (orange).`;
  const last = Math.max(...t.priority.order.map(s => s.served_at));
  let step = last;
  const column = (name, title) => {
    const read = t[name].order.filter(s => s.served_at <= step);
    const urgent = read.filter(s => s.urgent);
    const waiting = t[name].order.filter(s => s.arrival <= step && s.served_at > step);
    const oldest = waiting.length ? Math.max(...waiting.map(s => step - s.arrival)) : 0;
    const mean = urgent.length ? (urgent.reduce((a, s) => a + s.position, 0) / urgent.length).toFixed(1) : "-";
    return `<div class="card"><b>${title}</b><br>Mean position of urgent cases so far: ${mean}<br>Oldest waiting case: ${oldest} steps (${waiting.length} waiting)
      <table><tr><th>#</th><th>case</th><th>urgency</th><th>wait</th></tr>${read.map(s => `<tr class="${s.urgent ? "urgent" : ""} ${s.aged ? "aged" : ""}"><td>${s.position}</td><td>${esc(s.case)}</td><td>${s.urgency.toFixed(2)}</td><td>${s.wait}${s.aged ? " (ageing rule)" : ""}</td></tr>`).join("")}</table></div>`;
  };
  const draw = () => {
    $("triage").innerHTML = `<p>Step ${step} of ${last}</p><div class="row">${column("fifo", "First in, first out")}${column("priority", "Priority queue with ageing rule")}</div>`;
    if (step >= last) clearInterval(timer); else step++;
  };
  $("play").onclick = () => { clearInterval(timer); step = 0; draw(); timer = setInterval(draw, 500); };
  draw();   // the final state first; Play shows it live
}

// ---- Screen 3: benchmark grid and confusion matrices ----
async function loadGrid() {
  const b = await api("/api/benchmark");
  if (!b.cells.length) { $("grid").innerHTML = `<p>${esc(b.note)}</p>`; return; }
  const cell = (m, d) => b.cells.find(c => c.model === m && c.dataset === d);
  const n = b.models.length;
  const colour = r => `hsl(${n > 1 ? 120 * (n - r) / (n - 1) : 120},60%,80%)`;
  $("grid").innerHTML = `<p class="note">Mean ${esc(b.metric)} over seeds (± sample std when there is more than one seed). Colour = rank inside each dataset (green = 1, best). Click a cell for its confusion matrix. Read from ${esc(b.source)}.</p>
    <table><tr><th>model \\ dataset</th>${b.datasets.map(d => `<th>${esc(d)}</th>`).join("")}</tr>
    ${b.models.map(m => `<tr><th>${esc(m)}</th>${b.datasets.map(d => {
      const c = cell(m, d);
      return c ? `<td class="cell" style="background:${colour(c.rank)}" data-m="${esc(m)}" data-d="${esc(d)}">${c.mean.toFixed(3)}${c.std === null ? "" : " ± " + c.std.toFixed(3)}<br><small>rank ${c.rank}, ${c.n_seeds} seed(s)</small></td>` : "<td>-</td>";
    }).join("")}</tr>`).join("")}</table>`;
  $("grid").querySelectorAll("td.cell").forEach(td => td.onclick = () => loadMatrix(td.dataset.m, td.dataset.d));
}

async function loadMatrix(m, d) {
  $("matrix").innerHTML = "";
  const c = await api(`/api/confusion?model=${q(m)}&dataset=${q(d)}`);
  const max = Math.max(1, ...c.matrix.flat());
  $("matrix").innerHTML = `<h3>${esc(m)} on ${esc(d)}, seed ${c.seed}: test accuracy ${(100 * c.accuracy).toFixed(1)}%</h3>
    <p class="note">Rows: true class. Columns: predicted class. From the saved test probabilities.</p>
    <table><tr><th></th>${c.classes.map(x => `<th>${esc(x)}</th>`).join("")}</tr>
    ${c.matrix.map((row, i) => `<tr><th>${esc(c.classes[i])}</th>${row.map(v => `<td style="background:rgba(40,90,200,${(v / max).toFixed(2)})">${v}</td>`).join("")}</tr>`).join("")}</table>`;
}

init();
