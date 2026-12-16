import { $, h, api, motion, selectOptions, animateIn } from './ui.js';

let run,
  loading = false,
  tick = 0,
  timer = null,
  events = [],
  pinned = 0;
const ids = ['fifo', 'priority'];
const laneId = (lane) => (lane === 'fifo' ? 'fifo' : 'prio');
const label = (id) => run.params.labels[id];
const isUrgent = (id) => run.params.urgency[label(id)] === Math.max(...Object.values(run.params.urgency));
const fmt = (v) => (v == null ? '—' : String(v));
const average = (arr) => (arr.length ? (arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1) : '—');
const waits = [new Map(), new Map()];

export async function loadTriage() {
  if (run || loading) return;
  loading = true;
  try {
    run = await api('/api/triage');
    const { labels, age_limit, serve_every } = run.params;
    $('#triage-info').textContent =
      labels.length +
      ' cases · One arrives per tick, one read every ' +
      serve_every +
      ' ticks. Only cases the model defers; urgency = 1 − margin. A case waiting ' +
      age_limit +
      ' ticks jumps to the front. Arrivals are simulated.';
    // Extract event times once. Playback, scrubbing and the summary use the same timeline.
    for (const s of run.steps) {
      ids.forEach((lane, i) => {
        const id = s['served_' + lane];
        if (id != null) waits[i].set(id, s.t - id);
      });
      for (const q of s.priority)
        if (q.promoted && !events.some((e) => e.id === q.id)) {
          events.push({ tick: s.t + 1, id: q.id, age: s.t - q.id });
        }
    }
    pinned = events[0]?.id ?? 0;
    selectOptions(
      $('#follow'),
      labels.map((l, i) => [i, '#' + i + ' · ' + l]),
      pinned,
    );
    $('#timeline').max = run.steps.length;
    $('#player').hidden = false;
    render(0);
  } catch (e) {
    $('#triage-info').textContent = 'Unable to load the simulation. ' + e.message;
  } finally {
    loading = false;
  }
}
function playLabel() {
  $('#triage-go').textContent = timer
    ? 'Pause'
    : !tick
      ? 'Start'
      : tick === run.steps.length
        ? 'Replay'
        : 'Resume';
}
export function stopTriage() {
  clearInterval(timer);
  timer = null;
  if (run) playLabel();
}
function play() {
  if (tick === run.steps.length) render(0);
  timer = setInterval(
    () => {
      render(tick + 1);
      if (tick === run.steps.length) stopTriage();
    },
    Number($('#speed').value),
  );
  playLabel();
}
function seek(value) {
  stopTriage();
  render(Math.max(0, Math.min(run.steps.length, value)));
}
function jump(e) {
  if (!e) return;
  pinned = e.id;
  $('#follow').value = pinned;
  seek(e.tick);
}
$('#triage-go').onclick = () => (timer ? stopTriage() : play());
$('#prev').onclick = () => seek(tick - 1);
$('#next').onclick = () => seek(tick + 1);
$('#triage-reset').onclick = () => seek(0);
$('#speed').onchange = () => {
  if (timer) {
    stopTriage();
    play();
  }
};
$('#jump').onclick = () => jump(events.find((e) => e.tick > tick));
$('#promotion-jump').onclick = () => jump(events.find((e) => e.id === pinned));
$('#timeline').oninput = (e) => seek(Number(e.target.value));
$('#follow').onchange = (e) => {
  pinned = Number(e.target.value);
  render(tick);
};
$('#finish').onclick = () => {
  seek(run.steps.length);
  $('#summary').scrollIntoView({ block: 'nearest', behavior: motion.matches ? 'smooth' : 'instant' });
};
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopTriage();
});
function status(s, lane, queue) {
  const order = ids.indexOf(lane);
  if (!s || pinned > s.t) return 'Awaiting arrival';
  if (!queue.some((q) => q.id === pinned)) return 'Read after ' + waits[order].get(pinned) + ' ticks';
  return (
    'Position ' + (queue.findIndex((q) => q.id === pinned) + 1) + ' · Waiting ' + (s.t - pinned) + ' ticks'
  );
}
function drawLane(lane, queue, s) {
  const key = laneId(lane);
  const list = $('#' + key + '-list');
  const previous = new Map(Array.from(list.children, (node) => [node.dataset.id, node.offsetTop]));
  const nodes = queue.map((q) => {
    const id = q.id;
    const button = h(
      'button',
      {
        type: 'button',
        'aria-pressed': String(pinned === id),
        onclick: () => {
          pinned = id;
          $('#follow').value = id;
          render(tick);
        },
      },
      '#' + id,
      h('strong', { class: isUrgent(id) ? 'urgent' : '' }, label(id)),
      q.priority != null ? h('span', {}, (q.promoted ? '↑ Promoted · ' : '') + 'P' + q.priority) : null,
      h('small', {}, s.t - id + ' ticks'),
    );
    return h('li', { 'data-id': id, class: q.promoted ? 'promoted' : '' }, button);
  });
  const focused = list.contains(document.activeElement)
    ? document.activeElement.closest('li')?.dataset.id
    : null;
  list.replaceChildren(...nodes);
  if (focused) list.querySelector('[data-id="' + focused + '"] button')?.focus({ preventScroll: true });
  if (!nodes.length)
    list.append(h('li', { class: 'empty' }, !s ? 'Press Start to run the queue.' : 'No cases waiting.'));
  if (motion.matches && Number($('#speed').value) >= 150) {
    const positions = nodes.map((node) => node.offsetTop);
    nodes.forEach((node, i) => {
      const old = previous.get(node.dataset.id);
      const dy = old == null ? 16 : old - positions[i];
      if (dy)
        node.animate(
          [
            { transform: 'translateY(' + dy + 'px)', opacity: old == null ? 0 : 1 },
            { transform: 'none', opacity: 1 },
          ],
          { duration: Math.min(225, Number($('#speed').value) - 12), easing: 'ease-out' },
        );
    });
  }
  const served = s?.['served_' + lane];
  $('#' + key + '-now').textContent =
    served != null
      ? 'Read #' + served + ' · ' + label(served) + ' · Waited ' + (s.t - served) + ' ticks'
      : queue.length + ' waiting';
  const stat = (name, v) => h('div', {}, h('span', {}, name), h('strong', {}, fmt(v)));
  $('#' + key + '-stats').replaceChildren(
    stat('Mean urgent position', s?.stats['urgent_mean_pos_' + lane]),
    stat('Oldest wait (ticks)', s?.stats['oldest_wait_' + lane]),
  );
}
function render(k) {
  const s = run.steps[k - 1],
    n = run.steps.length;
  tick = k;
  playLabel();
  $('#prev').disabled = !tick;
  $('#next').disabled = tick === n;
  $('#finish').disabled = tick === n;
  $('#timeline').value = tick;
  $('#triage-tick').textContent = 'Tick ' + tick + ' / ' + n;
  $('#jump').disabled = !events.some((e) => e.tick > k);
  $('#promotion-jump').disabled = !events.some((e) => e.id === pinned);
  const last = events.findLast((e) => e.tick <= k);
  const message = last
    ? 'Tick ' +
      last.tick +
      ' · Case #' +
      last.id +
      ' promoted after ' +
      last.age +
      ' ticks · ' +
      s.stats.promotions +
      (s.stats.promotions === 1 ? ' case promoted' : ' cases promoted')
    : 'No promotions yet';
  if ($('#promotion').textContent !== message) $('#promotion').textContent = message;
  const queues = [s ? s.fifo.map((id) => ({ id })) : [], s?.priority ?? []];
  $('#trace').replaceChildren(
    ...ids.map((lane, i) =>
      h('div', {}, h('strong', {}, i ? 'Priority' : 'FIFO'), status(s, lane, queues[i])),
    ),
  );
  ids.forEach((lane, i) => drawLane(lane, queues[i], s));
  $('#summary').hidden = k !== n;
  $('.lanes').hidden = k === n;
  if (k === n) summary();
}
function summary() {
  const data = waits.map((m) => {
    const all = [...m.values()];
    return [
      average(all),
      average([...m].filter(([id]) => isUrgent(id)).map(([, w]) => w)),
      Math.max(...all),
      m.get(pinned),
    ];
  });
  const table = h(
    'table',
    {},
    h(
      'thead',
      {},
      h('tr', {}, ...['Wait in ticks', 'FIFO', 'Priority'].map((label) => h('th', {}, label))),
    ),
    h(
      'tbody',
      {},
      ['All cases · mean', 'Urgent cases · mean', 'Longest wait', 'Case #' + pinned].map((text, i) =>
        h('tr', {}, h('th', { scope: 'row' }, text), h('td', {}, data[0][i]), h('td', {}, data[1][i])),
      ),
    ),
  );
  const longest = Math.max(1, data[0][2], data[1][2]);
  const chart = h(
    'div',
    { class: 'wait-chart' },
    data.map((row, i) => {
      const bar = h('b');
      bar.style.width = (row[3] / longest) * 100 + '%';
      const time = row[3] + pinned + 1;
      return h(
        'button',
        { title: 'Jump to tick ' + time, onclick: () => seek(time) },
        i ? 'Priority' : 'FIFO',
        h('i', {}, bar),
        h('span', {}, row[3] + ' ticks'),
      );
    }),
  );
  $('#summary').replaceChildren(
    h('h2', {}, 'Both queues completed'),
    h(
      'p',
      { class: 'note' },
      run.params.labels.length +
        ' simulated cases per queue. Wait is the service tick minus the arrival tick.',
    ),
    table,
    h('h3', {}, 'Case #' + pinned + ' · ' + label(pinned)),
    chart,
    h(
      'p',
      { class: 'note' },
      'Select a bar to revisit that service tick. Compare the urgent average with the longest wait to see who benefits and who waits longer.',
    ),
  );
  animateIn($('#summary'));
}
