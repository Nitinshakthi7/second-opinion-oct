import { $, h, api, pct, button, selectOptions, animateIn, motion, download } from './ui.js';
import {
  metrics,
  practiceData,
  rankColumn,
  classStats,
  mostConfused,
  pointsFor,
  validDetail,
} from './metrics.js';

let data,
  practice = false,
  active,
  pins = [],
  generation = 0,
  detailId = 0,
  ordered = [],
  detail = null;
const tableBox = $('#bench-body'),
  grid = $('#bench-controls'),
  status = $('#bench-status');
const modeButtons = document.querySelectorAll('#mode button');
const note = (text) => h('p', { class: 'note' }, text);
const wrap = (table) => h('div', { class: 'table-wrap' }, table);
const header = (labels) =>
  h(
    'thead',
    {},
    h(
      'tr',
      {},
      labels.map((v) => h('th', { scope: 'col' }, v)),
    ),
  );
const fmt = (v) => (Number.isFinite(v) ? v.toFixed(3) : '—');
const cellAt = (m, d) => data.cells[m]?.[d];
const key = () => $('#metric').value;
const current = () => $('#dataset').value;
const sourceLabel = () => (practice ? 'Practice · synthetic' : 'Saved run');

modeButtons[0].onclick = () => loadBench(false, true);
modeButtons[1].onclick = () => loadBench(true, true);
$('#refresh').onclick = () => loadBench(false, true);
$('#metric').onchange = () => render(true);
$('#dataset').onchange = () => render(true);
export async function loadBench(toy = practice, force = false) {
  if (!force && data && practice === toy) return;
  const id = ++generation;
  ++detailId;
  data = null;
  practice = toy;
  modeButtons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === Number(toy))));
  status.className = '';
  status.textContent = 'Loading benchmark…';
  grid.hidden = true;
  try {
    const response = toy ? practiceData() : await api('/api/metrics');
    if (id !== generation) return;
    if (response.error) throw Error(response.error);
    if (!response.exists || !response.models.length) {
      status.className = 'empty';
      status.replaceChildren(
        h('h2', {}, 'No results yet'),
        h(
          'p',
          {},
          response.exists
            ? 'No full-training 28×28 runs were found.'
            : 'Waiting for ' + response.path + '.',
        ),
        note('Try the comparison, confusion matrix and risk chart with generated practice data.'),
        button('Explore practice data →', () => loadBench(true, true), 'btn'),
      );
      return;
    }
    data = response;
    status.className = toy ? 'practice-banner' : 'note';
    status.textContent = toy
      ? 'Practice only · Simulated scores, 120 synthetic cases per seed. These are not research results.'
      : 'Saved results · Full training set at 28×28. Runs with the same seed count once.';
    selectOptions(
      $('#dataset'),
      data.datasets.map((d) => [d, d]),
    );
    pins = [];
    active = data.models.find((m) => cellAt(m, current())) || data.models[0];
    grid.hidden = false;
    render(false);
  } catch (e) {
    if (id === generation) status.textContent = 'Could not load benchmark. ' + e.message;
  }
}
function togglePin(model) {
  if (pins.includes(model)) pins = pins.filter((m) => m !== model);
  else pins = [...pins.slice(-1), model];
  render(false);
  [...tableBox.querySelectorAll('.pin')]
    .find((b) => b.dataset.model === model)
    ?.focus({ preventScroll: true });
}
function render(reorder) {
  const dataset = current(),
    metric = key();
  const ranks = new Map(data.datasets.map((d) => [d, rankColumn(data, metric, d)]));
  const old = new Map(
    [...tableBox.querySelectorAll('tbody tr')].map((r) => [r.dataset.model, r.offsetTop]),
  );
  const rank = (m) => ranks.get(dataset).get(m)?.rank ?? Infinity;
  ordered = [...data.models].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  if (!Number.isFinite(rank(active)))
    active = ordered.find((m) => Number.isFinite(rank(m))) || ordered.find((m) => cellAt(m, dataset));
  const cols = [dataset, ...data.datasets.filter((d) => d !== dataset)];
  const table = h(
    'table',
    { class: 'heat' },
    h('caption', {}, sourceLabel() + ' · ' + metrics[metric] + ' · Sorted by ' + dataset),
    header(['Model', ...cols]),
    h(
      'tbody',
      {},
      ordered.map((model) => {
        const pin = button(pins.includes(model) ? 'Unpin' : 'Pin', () => togglePin(model), 'pin');
        pin.dataset.model = model;
        pin.setAttribute('aria-label', pin.textContent + ' ' + model);
        pin.setAttribute('aria-pressed', String(pins.includes(model)));
        const row = h(
          'tr',
          { 'data-model': model },
          h('th', { scope: 'row' }, h('div', { class: 'row' }, model, pin)),
        );
        for (const d of cols) {
          const r = ranks.get(d).get(model),
            cell = cellAt(model, d);
          if (!r) {
            row.append(h('td', {}, '—'));
            continue;
          }
          const seedCount = cell.scores?.[metric] ? Object.keys(cell.scores[metric]).length : cell.n_seeds;
          const spread = cell.spread?.[metric];
          const btn = h(
            'button',
            {
              'aria-pressed': String(active === model && dataset === d),
              onclick: () => {
                active = model;
                $('#dataset').value = d;
                render(true);
                tableBox
                  .querySelector('.heat td button[aria-pressed=true]')
                  ?.focus({ preventScroll: true });
              },
            },
            h('strong', {}, fmt(cell[metric])),
            spread != null ? ' ± ' + fmt(spread) : '',
            h(
              'small',
              {},
              'Rank ' + r.rank + ' / ' + r.n + ' · ' + seedCount + (seedCount === 1 ? ' seed' : ' seeds'),
            ),
          );
          const t = r.n === 1 ? 0 : (r.rank - 1) / (r.n - 1);
          const td = h('td', {}, btn);
          td.style.backgroundColor = ['#265449', '#467266', '#aac3ac', '#d4e1d2', '#edf0e2'][
            Math.round(t * 4)
          ];
          td.style.color = t < 0.375 ? 'white' : 'var(--ink)';
          row.append(td);
        }
        return row;
      }),
    ),
  );
  tableBox.replaceChildren(wrap(table));
  if (reorder && motion.matches)
    for (const row of table.querySelectorAll('tbody tr')) {
      const dy = (old.get(row.dataset.model) ?? row.offsetTop) - row.offsetTop;
      row.animate(
        [
          { transform: 'translateY(' + dy + 'px)', opacity: 0.5 },
          { transform: 'none', opacity: 1 },
        ],
        { duration: 300, easing: 'ease-out' },
      );
    }
  comparison();
  showDetail(active, dataset);
}
function comparison() {
  const metric = key(),
    dataset = current();
  const models = pins.length ? pins : [active];
  const pane = $('#comparison');
  pane.replaceChildren(
    h(
      'div',
      { class: 'row' },
      h('h2', {}, pins.length === 2 ? 'Model comparison' : 'Seed scores'),
      h('span', { class: 'mono' }, sourceLabel() + ' / ' + dataset),
    ),
  );
  const cards = models.map((m) => {
    const cell = cellAt(m, dataset),
      scores = cell?.scores?.[metric] || {};
    const title = h('h3', {}, m + ' · ' + fmt(cell?.[metric]));
    const rows = Object.entries(scores).map(([seed, v]) => {
      const fill = h('i');
      fill.style.width = pct(v);
      return h('div', { class: 'score' }, 'Seed ' + seed, h('div', {}, fill), fmt(v));
    });
    return h('div', {}, title, rows.length ? rows : note('No per-seed scores for this selection.'));
  });
  pane.append(h('div', { class: 'compare-cols' }, cards));
  if (pins.length === 2) {
    const [a, b] = pins.map((m) => cellAt(m, dataset)?.[metric]);
    if (Number.isFinite(a) && Number.isFinite(b))
      pane.append(
        note(
          pins[0] +
            ' minus ' +
            pins[1] +
            ' · ' +
            (a - b).toFixed(3) +
            ' ' +
            metrics[metric] +
            '. This difference alone does not establish significance.',
        ),
      );
  } else pane.append(note('Pin two models to keep them in view as the rankings change.'));
}
async function showDetail(model, dataset) {
  const id = ++detailId;
  const pane = $('#confusion');
  detail = null;
  pane.replaceChildren(note('Loading matrix…'));
  try {
    const info = practice
      ? cellAt(model, dataset).detail
      : await api(
          '/api/confusion?model=' + encodeURIComponent(model) + '&dataset=' + encodeURIComponent(dataset),
        );
    if (id !== detailId) return;
    if (!validDetail(info)) throw Error('Invalid matrix dimensions or counts.');
    detail = info;
    const { matrix, classes } = info,
      stats = classStats(matrix),
      pair = mostConfused(matrix);
    const max = Math.max(1, ...matrix.flat());
    const matrixTable = h(
      'table',
      {},
      header(['True ↓ / Predicted →', ...classes]),
      h(
        'tbody',
        {},
        matrix.map((row, i) =>
          h(
            'tr',
            {},
            h('th', { scope: 'row' }, classes[i]),
            row.map((v, j) => {
              const td = h('td', {}, String(v));
              td.style.backgroundColor = 'rgba(39,89,77,' + (v / max) * 0.33 + ')';
              if (pair && ((i === pair.i && j === pair.j) || (i === pair.j && j === pair.i)))
                td.className = 'confused';
              return td;
            }),
          ),
        ),
      ),
    );
    const breakdown = h(
      'table',
      {},
      header(['Class', 'Precision', 'Recall', 'F1', 'Count']),
      h(
        'tbody',
        {},
        stats.map((s, i) =>
          h(
            'tr',
            {},
            h('th', { scope: 'row' }, classes[i]),
            ...[s.precision, s.recall, s.f1].map((v) => h('td', {}, pct(v))),
            h('td', {}, String(s.support)),
          ),
        ),
      ),
    );
    const pairText = pair
      ? 'Most confused pair · ' +
        classes[pair.i] +
        ' and ' +
        classes[pair.j] +
        '. ' +
        pair.total +
        ' errors across both directions.'
      : 'No off-diagonal errors in this matrix.';
    const card = h(
      'div',
      { class: 'card matrix' },
      h(
        'span',
        { class: 'mono' },
        sourceLabel() + ' / ' + model + ' / ' + dataset + ' / Seed ' + (info.seed ?? 'unspecified'),
      ),
      h('h2', {}, 'Classification errors'),
      h('p', {}, pairText),
      h('div', { class: 'matrix-cols' }, wrap(matrixTable), wrap(breakdown)),
      note('One matrix only. A dash marks an undefined ratio. The ranking above averages available seeds.'),
    );
    pane.replaceChildren(card, riskChart(info));
    animateIn(pane);
  } catch (e) {
    if (id === detailId)
      pane.replaceChildren(
        h(
          'div',
          { class: 'card' },
          h('h3', {}, model + ' · ' + dataset),
          note(e.status === 404 ? 'No confusion matrix saved for this pair.' : e.message),
          note('Per-class metrics and risk data require saved evaluation details.'),
        ),
      );
  }
}
function riskChart(info) {
  const points = pointsFor(info);
  const card = h(
    'div',
    { class: 'card risk' },
    h('span', { class: 'mono' }, sourceLabel() + ' / Seed ' + (info.seed ?? 'unspecified')),
    h('h2', {}, 'Risk and coverage'),
    note(
      'Coverage is the share of cases answered. Risk is the error rate among those answers. Each point uses a different decision threshold.',
    ),
  );
  if (!points.length) {
    card.append(note('No evaluated risk–coverage points saved with this matrix.'));
    return card;
  }
  const canvas = h('canvas', { width: 1000, height: 320, 'aria-hidden': 'true' });
  const slider = h('input', {
    type: 'range',
    min: 0,
    max: points.length - 1,
    value: Math.floor(points.length / 2),
    'aria-label': 'Inspect risk and coverage points',
  });
  const readout = h('output');
  function draw() {
    const g = canvas.getContext('2d');
    const x = (p) => 70 + 880 * p.coverage,
      y = (p) => 258 - 226 * p.risk;
    g.clearRect(0, 0, 1000, 320);
    g.lineWidth = 1;
    g.font = '20px Plex, monospace';
    g.fillStyle = '#625e57';
    for (let i = 0; i <= 4; i++) {
      const yy = 258 - i * 56.5;
      g.strokeStyle = '#ddd6cb';
      g.beginPath();
      g.moveTo(70, yy);
      g.lineTo(950, yy);
      g.stroke();
      g.fillText(i * 25 + '%', 9, yy + 6);
      g.fillText(i * 25 + '%', 55 + i * 220, 296);
    }
    g.strokeStyle = '#27594d';
    g.lineWidth = 4;
    g.beginPath();
    points.forEach((p) => g.lineTo(x(p), y(p)));
    g.stroke();
    points.forEach((p, i) => {
      const selected = i === Number(slider.value);
      g.fillStyle = selected ? '#ae3d20' : '#27594d';
      g.beginPath();
      g.arc(x(p), y(p), selected ? 11 : 5, 0, 2 * Math.PI);
      g.fill();
    });
    const p = points[slider.value];
    readout.textContent =
      'Coverage ' +
      pct(p.coverage) +
      '  /  Risk ' +
      pct(p.risk) +
      (p.threshold != null ? '  /  Threshold ' + p.threshold : '');
  }
  slider.oninput = draw;
  draw();
  card.append(
    canvas,
    readout,
    slider,
    note('Horizontal axis · Coverage. Vertical axis · Risk. Move the slider to inspect each point.'),
  );
  return card;
}
function fileName(ext) {
  return 'second-opinion-' + (practice ? 'practice' : 'saved') + '.' + ext;
}
$('#json').onclick = () =>
  download(
    fileName('json'),
    JSON.stringify(
      {
        source: sourceLabel(),
        metric: key(),
        dataset: current(),
        selected: active,
        pins,
        benchmark: data,
        detail,
      },
      null,
      2,
    ),
  );
$('#csv').onclick = () => {
  const lines = [['source', 'model', 'dataset', 'metric', 'mean', 'sample_sd', 'seed_count', 'rank']];
  for (const d of data.datasets) {
    const ranks = rankColumn(data, key(), d);
    for (const m of ordered) {
      const cell = cellAt(m, d),
        values = cell?.scores?.[key()];
      if (!cell) continue;
      lines.push([
        sourceLabel(),
        m,
        d,
        key(),
        cell[key()],
        cell.spread?.[key()],
        values ? Object.keys(values).length : cell.n_seeds,
        ranks.get(m)?.rank,
      ]);
    }
  }
  function quote(v) {
    const s = String(v ?? '');
    return '"' + (/^[=+@-]/.test(s) ? "'" : '') + s.replaceAll('"', '""') + '"';
  }
  download(
    fileName('csv'),
    lines.map((row) => row.map(quote).join(',')).join('\r\n'),
    'text/csv;charset=utf-8',
  );
};
