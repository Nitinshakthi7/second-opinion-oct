import { $, h, button, motion } from './ui.js';

// Both images have the same pixel coordinates, magnification and pan.
// The divider clips a container, so its position never changes registration.
export function openViewer(result, index = 0) {
  const dialog = $('#viewer'),
    source = document.activeElement?.getBoundingClientRect();
  const makeImage = (src, alt) => h('img', { src, alt, draggable: 'false' });
  const input = makeImage(result.input_image, 'Input');
  const other = makeImage(result.neighbours[index].image, 'Comparison case');
  const mask = h('div', { class: 'mask' }, input);
  const stage = h(
    'div',
    {
      class: 'stage',
      tabindex: 0,
      role: 'group',
      'aria-label': 'Drag or use arrow keys to pan while zoomed',
    },
    other,
    mask,
  );
  const divider = h('input', {
    type: 'range',
    min: 0,
    max: 100,
    value: 50,
    'aria-label': 'Comparison divider',
  });
  const detail = h('p', { class: 'note' });
  const zoom = h('input', {
    type: 'range',
    min: 1,
    max: 6,
    step: 0.25,
    value: 1,
    'aria-label': 'Zoom both images',
  });
  const amount = h('output');
  const caption = h('strong');
  let dx = 0,
    dy = 0,
    drag = null;
  function redraw() {
    const limit = ((zoom.value - 1) * stage.clientWidth) / 2;
    dx = Math.max(-limit, Math.min(limit, dx));
    dy = Math.max(-limit, Math.min(limit, dy));
    for (const img of [input, other])
      img.style.transform = 'translate(' + dx + 'px,' + dy + 'px) scale(' + zoom.value + ')';
    mask.style.clipPath = 'inset(0 ' + (100 - divider.value) + '% 0 0)';
    stage.style.setProperty('--split', divider.value + '%');
    amount.textContent = Number(zoom.value).toFixed(2) + '×';
  }
  divider.oninput = zoom.oninput = redraw;
  stage.onpointerdown = (e) => {
    stage.setPointerCapture(e.pointerId);
    const edge = stage.getBoundingClientRect().left + (stage.clientWidth * divider.value) / 100;
    drag = {
      split: Math.abs(e.clientX - edge) < 18 || zoom.value === '1',
      x: e.clientX - dx,
      y: e.clientY - dy,
    };
  };
  stage.onpointermove = (e) => {
    if (!drag) return;
    if (drag.split)
      divider.value = ((e.clientX - stage.getBoundingClientRect().left) * 100) / stage.clientWidth;
    else {
      dx = e.clientX - drag.x;
      dy = e.clientY - drag.y;
    }
    redraw();
  };
  stage.onlostpointercapture = () => {
    drag = null;
  };
  stage.onkeydown = (e) => {
    const step = { ArrowLeft: [-15, 0], ArrowRight: [15, 0], ArrowUp: [0, -15], ArrowDown: [0, 15] }[e.key];
    if (step) {
      e.preventDefault();
      dx += step[0];
      dy += step[1];
      redraw();
    }
  };
  function choose(i) {
    const n = result.neighbours[i];
    other.src = n.image;
    caption.textContent = 'Case ' + (i + 1) + ' · ' + n.true_label;
    detail.textContent = result.illustrated
      ? 'Illustrated pair · Synthetic grids'
      : (result.stub ? 'Simulated retrieval · ' : '') +
        'Training case #' +
        n.train_index +
        ' · Distance ' +
        n.distance;
    [...options.children].forEach((el, j) => el.setAttribute('aria-pressed', String(i === j)));
  }
  const options = h(
    'div',
    { class: 'pair-options' },
    result.neighbours.map((n, i) => button('0' + (i + 1), () => choose(i))),
  );
  const reset = button('Reset', () => {
    zoom.value = 1;
    divider.value = 50;
    redraw();
  });
  dialog.replaceChildren(
    h(
      'div',
      { class: 'row' },
      h('h2', {}, 'Compare scans'),
      button('Close ×', () => dialog.close()),
    ),
    h('div', { class: 'row' }, h('strong', {}, 'Input'), caption),
    stage,
    divider,
    h('div', { class: 'zoom-bar' }, 'Zoom', zoom, amount, reset),
    h(
      'p',
      { class: 'note' },
      'Drag the divider to compare. Zoom in and drag either side to pan both images.',
    ),
    options,
    detail,
  );
  dialog.onclick = (e) => {
    if (
      e.target === dialog &&
      (e.clientX < dialog.getBoundingClientRect().left ||
        e.clientX > dialog.getBoundingClientRect().right ||
        e.clientY < dialog.getBoundingClientRect().top ||
        e.clientY > dialog.getBoundingClientRect().bottom)
    )
      dialog.close();
  };
  dialog.showModal();
  choose(index);
  redraw();
  const resize = new ResizeObserver(redraw);
  resize.observe(stage);
  dialog.onclose = () => resize.disconnect();
  if (source && motion.matches) {
    const to = dialog.getBoundingClientRect();
    const x = source.left + source.width / 2 - to.left - to.width / 2,
      y = source.top + source.height / 2 - to.top - to.height / 2;
    dialog.animate(
      [
        { transform: 'translate(' + x + 'px,' + y + 'px) scale(.32)', opacity: 0.25 },
        { transform: 'none', opacity: 1 },
      ],
      { duration: 240, easing: 'ease-out' },
    );
  }
}
