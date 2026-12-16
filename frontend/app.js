import { $, h, api, button, pct, motion, animateIn } from './ui.js';
import { lesson } from './lesson.js';
import { loadTriage, stopTriage } from './triage.js';
import { loadBench } from './benchmark.js';
import { openViewer } from './viewer.js';

const tabs = ['single', 'triage', 'bench'];
let selectedTab,
  isStub = true;
function showTab(name) {
  selectedTab = name;
  $('h1').textContent = $('#nav-' + name).textContent;
  document.title = $('h1').textContent + ' · Second Opinion';
  for (const t of tabs) {
    $('#tab-' + t).hidden = t !== name;
    const btn = $('#nav-' + t);
    btn.setAttribute('aria-selected', String(t === name));
    btn.tabIndex = t === name ? 0 : -1;
  }
  $('.badge-stub').hidden = name === 'bench' || (name === 'single' && !isStub);
  if (name !== 'triage') stopTriage();
  if (name === 'triage') loadTriage();
  if (name === 'bench') loadBench();
}
function activate(name) {
  if (name === selectedTab) {
    scrollTo(0, 0);
    return;
  }
  history.pushState(null, '', location.pathname + '#' + name);
  showTab(name);
  scrollTo({ top: 0, behavior: 'instant' });
}
for (const [i, t] of tabs.entries()) {
  const btn = $('#nav-' + t);
  btn.onclick = () => activate(t);
  btn.onkeydown = (e) => {
    const k = { ArrowLeft: (i + 2) % 3, ArrowRight: (i + 1) % 3, Home: 0, End: 2 }[e.key];
    if (k === undefined) return;
    e.preventDefault();
    $('#nav-' + tabs[k]).focus();
    activate(tabs[k]);
  };
}
function fromHash() {
  const name = location.hash.slice(1);
  showTab(tabs.includes(name) ? name : 'single');
}
addEventListener('hashchange', fromHash);
fromHash();

// Current case and reveal state are independent of the hypothetical sliders.
let thumbs = [],
  chosen = null,
  request = 0;
const result = $('#result');
const names = { blank: 'Blank square', noise: 'Random noise' };
function status(message, failed = false) {
  $('#status').textContent = message;
  $('#status').classList.toggle('error', failed);
}
function gallery() {
  $('#thumbs').replaceChildren(
    ...thumbs.map((item, i) => {
      const name =
        names[item.id] ||
        ($('#blind').checked ? 'Case ' + String(i + 1).padStart(2, '0') : item.true_label);
      return h(
        'button',
        {
          class: 'tile',
          'aria-pressed': String(chosen === item),
          onclick: () => predict(item.image, item),
        },
        h('img', { src: item.image, alt: '' }),
        h('span', {}, name),
      );
    }),
  );
}
$('#blind').onchange = () => {
  gallery();
  if ($('#blind').checked) start(null);
};
Promise.all([api('/api/thumbnails'), api('/api/health')])
  .then(([data, health]) => {
    thumbs = data;
    isStub = health.stub;
    $('.badge-stub').hidden = selectedTab === 'bench' || (selectedTab === 'single' && !isStub);
    $('#source').textContent =
      health.data_source === 'synthetic'
        ? 'Synthetic images · No local OCTMNIST file was found.'
        : 'OCTMNIST · First two test images per class in file order, followed by two controls.';
    gallery();
  })
  .catch(() => {
    $('#source').textContent = 'Gallery unavailable. Start the local API or use a guided example.';
  });

function start(item) {
  chosen = item;
  document
    .querySelectorAll('#thumbs button')
    .forEach((b, i) => b.setAttribute('aria-pressed', String(thumbs[i] === item)));
  result.hidden = true;
  status('');
  return ++request;
}
async function predict(image, item) {
  const id = start(item);
  status('Preparing the case…');
  try {
    const r = await api('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image }),
    });
    if (id !== request) return;
    status('');
    const title = item
      ? names[item.id] || 'Case ' + String(thumbs.indexOf(item) + 1).padStart(2, '0')
      : 'Uploaded image';
    present(r, title, item?.true_label);
  } catch (error) {
    if (id === request)
      status(
        error.status === 400
          ? 'Choose a readable image file.'
          : error.status === 413
            ? 'Image exceeds 5 MB.'
            : 'Unable to load the prediction. ' + error.message,
        true,
      );
  }
}
function upload(file) {
  if (!file) return;
  const id = start(null);
  if (!file.type.startsWith('image/')) return status('Please choose an image.', true);
  if (file.size > 5 * 1024 * 1024) return status('File exceeds the 5 MB limit.', true);
  const reader = new FileReader();
  reader.onload = () => {
    if (id === request) predict(reader.result, null);
  };
  reader.onerror = () => {
    if (id === request) status('Image could not be read.', true);
  };
  reader.readAsDataURL(file);
}
$('#upload').onchange = (e) => {
  upload(e.target.files[0]);
  e.target.value = '';
};
const zone = $('.upload');
zone.ondragover = (e) => {
  e.preventDefault();
  zone.classList.add('dragging');
};
zone.ondragleave = () => zone.classList.remove('dragging');
zone.ondrop = (e) => {
  e.preventDefault();
  zone.classList.remove('dragging');
  upload(e.dataTransfer.files[0]);
};

const note = (text) => h('p', { class: 'note' }, text);
const tag = (text) => h('span', { class: 'mono' }, text);
function lessonCase(n) {
  start(null);
  present(lesson(n), 'Illustrated case · ' + n + ' matches', null);
}
$('#disagree').onclick = () => lessonCase(2);
$('#agree').onclick = () => lessonCase(4);
const example = Number(new URLSearchParams(location.search).get('example'));
if (selectedTab === 'single' && [2, 4].includes(example)) {
  lessonCase(example);
  // Keep the illustrated case in view when the API gallery fills in above it.
  const arrival = request;
  const onGallery = new MutationObserver(() => {
    onGallery.disconnect();
    if (selectedTab === 'single' && request === arrival)
      result.scrollIntoView({ block: 'start', behavior: 'instant' });
  });
  onGallery.observe($('#thumbs'), { childList: true });
}

function present(r, title, label) {
  const scores = Object.entries(r.probs).sort((a, b) => b[1] - a[1]);
  const gap = Math.round((scores[0][1] - scores[1][1]) * 10000) / 10000;
  const count = r.neighbours.filter((n) => n.true_label === r.label).length;
  const rows = scores.map(([name, value]) => {
    const bar = h('i', {});
    bar.style.width = pct(value);
    return h('div', { class: 'score' }, name, h('div', {}, bar), pct(value));
  });
  const scorecard = h(
    'section',
    { class: 'card scorecard' },
    tag('02 / Prediction'),
    h('h2', {}, r.label + ' · ' + pct(r.confidence)),
    ...rows,
    note('Top two differ by ' + pct(gap) + ' of the score scale. Confidence is uncalibrated.'),
  );
  const thumb = button(
    h('img', { src: r.input_image, alt: 'Compare input with five cases' }),
    () => {
      revealCases();
      openViewer(r);
    },
    'zoom-input',
  );
  const input = h(
    'section',
    { class: 'card input' },
    tag('01 / Input'),
    thumb,
    note('28×28 greyscale, enlarged for display'),
  );
  const evidence = h('div', { class: 'evidence', hidden: true });
  const verdict = h('div', { hidden: true });
  const show = button('Show five cases ↓', revealCases, 'btn');
  const prompt = h('div', { class: 'row case-title' }, h('h2', {}, title), show);
  const resultsHeader = r.illustrated
    ? 'Illustration · Synthetic grids and scores'
    : r.stub
      ? 'STUB DATA: not a model output.'
      : 'Model output';
  const compare = h(
    'section',
    { class: 'card vote-card' },
    tag('03 / Your decision'),
    h('h3', {}, 'Would you report or defer?'),
    note(
      label
        ? 'Inspect the five cases before voting. The reference label appears with the verdict.'
        : 'Inspect the five cases before voting. Compare your choice with the rule.',
    ),
    h(
      'div',
      { class: 'votes' },
      button('Report', () => revealVerdict('Report')),
      button('Defer', () => revealVerdict('Defer')),
    ),
    button('Skip vote and reveal →', () => revealVerdict(null), 'text-button'),
  );
  const top = h('div', { class: 'investigate' }, input, scorecard, compare);
  const neighbors = h('div', { class: 'neighbors' });
  function highlight(n) {
    rows.forEach((row, j) => row.classList.toggle('lit', scores[j][0] === n?.true_label));
  }
  r.neighbours.forEach((n, i) => {
    const match = r.label === n.true_label;
    const tile = h(
      'button',
      {
        class: 'tile ' + (match ? 'match' : 'different'),
        onclick: () => openViewer(r, i),
        onpointerenter: () => highlight(n),
        onpointerleave: () => highlight(null),
        onfocus: () => highlight(n),
        onblur: () => highlight(null),
      },
      h('img', { src: n.image, alt: '' }),
      h('strong', {}, n.true_label),
      h('span', {}, match ? '✓ Matches' : '× Differs from prediction'),
    );
    neighbors.append(tile);
  });
  const guide = r.illustrated
    ? 'Synthetic examples for exploring the rule.'
    : r.stub
      ? 'Neighbour selection and distances are simulated.'
      : "The most similar training cases by the model's own features, with their true labels. They do not prove why the model answered.";
  const gradcam = r.gradcam
    ? h('img', { src: r.gradcam, alt: 'Grad-CAM heat map' })
    : h('div', { class: 'no-map' }, 'Unavailable for this case');
  evidence.append(
    h(
      'section',
      { class: 'card' },
      h('h3', {}, count + ' of ' + r.neighbours.length + ' cases agree'),
      neighbors,
      note(guide),
    ),
    h(
      'section',
      { class: 'card cam' },
      h('h3', {}, 'Grad-CAM'),
      gradcam,
      note(
        "Grad-CAM shows where the model's gradients are large. It is not proof of the model's reasoning.",
      ),
    ),
  );
  function revealCases(event) {
    if (!evidence.hidden) return;
    show.hidden = true;
    evidence.hidden = false;
    animateIn(evidence);
    for (const btn of compare.querySelectorAll('button')) btn.disabled = false;
    if (event) {
      neighbors.firstElementChild.focus({ preventScroll: true });
      evidence.scrollIntoView({ behavior: motion.matches ? 'smooth' : 'instant', block: 'nearest' });
    }
  }
  function revealVerdict(vote) {
    revealCases();
    const reported = r.verdict === 'AUTO-REPORT';
    const decision = h(
      'section',
      { class: 'verdict ' + (reported ? 'positive' : ''), role: 'status' },
      tag(resultsHeader),
      h('h2', {}, r.verdict),
      h('p', {}, r.reason),
      label
        ? h(
            'p',
            {},
            h('strong', {}, 'Dataset label · ' + label),
            label === r.label ? ' · Matches the top score' : ' · Differs from the top score',
          )
        : null,
      vote
        ? h(
            'p',
            {},
            'Your vote · ' +
              vote +
              '   /   ' +
              (reported === (vote === 'Report') ? 'Agrees with the rule' : 'Differs from the rule'),
          )
        : null,
      note('Research and teaching prototype. Not a diagnostic tool.'),
    );
    verdict.replaceChildren(decision, simulation(r, gap, count));
    verdict.hidden = false;
    animateIn(verdict);
    verdict.scrollIntoView({ behavior: motion.matches ? 'smooth' : 'instant', block: 'nearest' });
  }
  result.replaceChildren(prompt, tag(resultsHeader), h('div', { class: 'review' }, top, evidence), verdict);
  for (const b of compare.querySelectorAll('button')) b.disabled = true;
  result.hidden = false;
  if (r.illustrated || !$('#blind').checked) revealCases();
  if (!$('#blind').checked) revealVerdict(null);
  if (selectedTab === 'single')
    result.scrollIntoView({
      behavior: motion.matches && !r.illustrated ? 'smooth' : 'instant',
      block: 'start',
    });
}

function simulation(r, gap, count) {
  const original = r.thresholds || (r.stub ? { margin: 0.2, agreement: 3 } : null);
  if (!original) return note('Rule parameters unavailable for this run.');
  const margin = h('input', {
    type: 'range',
    min: 0,
    max: 100,
    step: 0.1,
    'aria-label': 'Minimum score gap',
  });
  const matches = h('input', {
    type: 'range',
    min: 1,
    max: r.neighbours.length,
    step: 1,
    'aria-label': 'Minimum matching labels',
  });
  const out = h('strong', { 'aria-live': 'polite' }),
    row1 = h('span'),
    row2 = h('span');
  function update() {
    const a = gap >= Number(margin.value) / 100,
      b = count >= Number(matches.value);
    row1.textContent =
      'Gap ' + pct(gap) + ' / required ' + pct(margin.value / 100) + ' · ' + (a ? 'Pass' : 'Fail');
    row2.textContent = 'Matches ' + count + ' / required ' + matches.value + ' · ' + (b ? 'Pass' : 'Fail');
    out.textContent = 'What if?   ' + (a && b ? 'Auto-report' : 'Defer');
  }
  function reset() {
    margin.value = original.margin * 100;
    matches.value = original.agreement;
    update();
  }
  margin.oninput = matches.oninput = update;
  reset();
  return h(
    'section',
    { class: 'card simulation' },
    h('div', { class: 'row' }, h('h3', {}, 'Test the rule'), button('Reset rule', reset)),
    note('Practice only. Changing these sliders leaves the original verdict above intact.'),
    h('label', {}, row1, margin),
    h('label', {}, row2, matches),
    out,
  );
}
