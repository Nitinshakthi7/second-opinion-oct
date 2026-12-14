import { gridImage, lesson } from './lesson.js';
import { iris, retina, section } from './optics.js';

const $ = (s) => document.querySelector(s);
const all = (s) => Array.from(document.querySelectorAll(s));
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const compact = matchMedia('(max-width: 760px)');
const clamp = (x) => Math.max(0, Math.min(1, x));
const host = $('#optics');
const maps = [iris(innerWidth < 640 ? 780 : 1320), retina(768), section(600)];
const drawing = document.createElement('canvas');
drawing.width = drawing.height = maps[0].width;
host.append(drawing);
const ctx = drawing.getContext('2d');
function software(t, dx, dy, turn, tilt) {
  const s = drawing.width;
  ctx.clearRect(0, 0, s, s);
  maps.forEach((map, i) => {
    const opacity = clamp(1 - Math.abs(t - i));
    if (!opacity) return;
    ctx.globalAlpha = opacity;
    const w = i === 0 ? 0.81 : i === 1 ? 0.8 : 0.66;
    ctx.save();
    ctx.translate(s / 2, s / 2);
    ctx.rotate(turn * 0.3);
    ctx.scale(Math.cos(turn * 0.62), Math.cos(tilt * 0.62));
    ctx.translate(-s / 2, -s / 2);
    ctx.drawImage(map, ((1 - w) * s) / 2, ((1 - w) * s) / 2, w * s, w * s);
    ctx.restore();
  });
  ctx.globalAlpha = 1;
}
let render = software;
// Assemble the actual scan pixel by pixel, then send the grid into the feature layers.
// At rest the original image stays in the DOM, with no resampling or added detail.
const pixels = document.createElement('canvas');
pixels.width = pixels.height = 840;
pixels.className = 'net';
$('.instrument').append(pixels);
const grid = pixels.getContext('2d');
grid.imageSmoothingEnabled = false;
const scan = $('.sample img');
function drawPixels(t) {
  const mix = clamp((Math.abs(t - 3) - 0.16) / 0.38);
  const visible = mix > 0 && mix < 1 && scan.naturalWidth && !reduce.matches;
  pixels.style.opacity = visible ? String(1 - mix * mix) : '0';
  $('.sample').style.opacity = mix === 0 ? '1' : '0';
  if (!visible) return;
  grid.clearRect(0, 0, 840, 840);
  for (let row = 0; row < 28; row++)
    for (let col = 0; col < 28; col++) {
      const phase = col * 29 + row * 13;
      const u = col - 13.5,
        v = row - 13.5;
      const scale = 1 + mix * 0.42 * Math.sin(phase);
      const size = 18 * (1 - 0.72 * mix);
      let x = 420 + u * 18 * scale,
        y = 420 + v * 18 * scale;
      if (t < 3) {
        x += mix * 98 * Math.sin(phase * 0.28);
        y += mix * 138 * Math.cos(phase * 0.39);
      } else {
        x = x * (1 - mix) + 125 * mix;
        y = y * (1 - mix) + (420 + ((row % 6) - 2.5) * 64) * mix;
      }
      grid.drawImage(
        scan,
        col,
        row,
        1,
        1,
        Math.round(x - size / 2),
        Math.round(y - size / 2),
        Math.ceil(size),
        Math.ceil(size),
      );
    }
}

const net = document.createElement('canvas');
net.className = 'net';
net.width = net.height = 900;
$('.instrument').append(net);
const pen = net.getContext('2d');
function network(t) {
  pen.clearRect(0, 0, 900, 900);
  let last = [];
  [6, 10, 8, 4].forEach((n, i) => {
    const column = [];
    for (let j = 0; j < n; j++) {
      const x = 134 + i * 205,
        y = 450 + (j - (n - 1) / 2) * (i === 3 ? 124 : 68);
      column.push([x, y]);
      for (const [ax, ay] of last) {
        pen.beginPath();
        pen.moveTo(ax, ay);
        pen.lineTo(ax + (x - ax) * clamp(t * 4 - i + 0.75), ay + (y - ay) * clamp(t * 4 - i + 0.75));
        pen.strokeStyle = 'rgba(58,76,58,.27)';
        pen.lineWidth = 1.6;
        pen.stroke();
      }
      pen.beginPath();
      pen.arc(x, y, i === 3 ? 12 : 8, 0, Math.PI * 2);
      pen.fillStyle = i === 3 ? '#ae3d20' : '#27594d';
      pen.fill();
      if (i === 3) {
        pen.font = '22px Plex,monospace';
        pen.fillText(['CNV', 'DME', 'DRUSEN', 'NORMAL'][j], x + 30, y + 8);
      }
    }
    last = column;
  });
}

const chapters = all('.chapter'),
  nav = all('.anchors a');
const captions = [
  'Illustration · Drag to rotate',
  'Cutaway · Drag to rotate',
  'OCT layers · Illustration',
  'OCTMNIST · Test image',
  'Network · Schematic',
];
const instrument = $('.instrument'),
  views = all('[data-view]');
let stops = [],
  links = [],
  pageHeight = 0,
  end = 0;
let frame = 0,
  px = 0,
  py = 0,
  tx = 0,
  ty = 0,
  lastT = -1,
  turn = 0,
  tilt = 0,
  grab = null,
  started = 0;
let smooth = null;
function layout() {
  const middle = compact.matches ? ($('.visual').offsetHeight + innerHeight) / 2 : innerHeight / 2;
  stops = chapters.map((el, i) =>
    i ? el.getBoundingClientRect().top + scrollY + el.offsetHeight / 2 - middle : 0,
  );
  links = nav.map((link) => $(link.hash).getBoundingClientRect().top + scrollY);
  end = $('.journey').offsetHeight;
  pageHeight = document.documentElement.scrollHeight - innerHeight;
  lastT = -1;
  requestDraw();
}
function requestDraw() {
  if (!frame) frame = requestAnimationFrame(update);
}
function update(now) {
  frame = 0;
  const scroll = scrollY;
  $('.progress').style.transform = 'scaleX(' + clamp(scroll / Math.max(pageHeight, 1)) + ')';
  const active = Math.max(
    0,
    links.findLastIndex((y) => scroll + innerHeight * 0.5 >= y),
  );
  nav.forEach((a, i) => a.classList.toggle('current', i === active));
  $('.anchors').style.setProperty('--left', nav[active].offsetLeft + 'px');
  $('.anchors').style.setProperty('--width', nav[active].offsetWidth + 'px');
  if (scroll > end) return;
  const i = Math.max(
    0,
    stops.findLastIndex((y) => scroll >= y),
  );
  let t = i + (i === 4 ? 0 : clamp((scroll - stops[i]) / (stops[i + 1] - stops[i])));
  if (reduce.matches) t = Math.round(t);
  const stage = Math.round(t);
  const diff = Math.abs(tx - px) + Math.abs(ty - py);
  const intro = started && !reduce.matches ? Math.pow(1 - clamp((now - started) / 1050), 3) : 0;
  if (diff < 0.002 && t === lastT && !started) return;
  if (diff > 0.002) {
    px += (tx - px) * 0.09;
    py += (ty - py) * 0.09;
    requestDraw();
  }
  if (intro > 0) requestDraw();
  else started = 0;
  if (stage !== Math.round(lastT)) {
    $('.caption').textContent =
      render === software && stage === 1 ? 'Retina · Illustration' : captions[stage];
    views.forEach((b, k) => b.setAttribute('aria-pressed', String(stage === k)));
    instrument.style.cursor = stage < 3 ? 'grab' : 'default';
  }
  if (lastT < 3 || t < 3) render(t, px, py, turn, tilt, intro);
  $('.reticle').style.opacity = clamp(1 - t * 2.5 - intro - Math.abs(turn));
  $('.beam').style.opacity = render === software ? clamp(1 - Math.abs(t - 1) * 3.4) : 0;
  $('.beam').style.top = 50 + (t - 1) * 86 + '%';
  drawPixels(t);
  net.style.opacity = clamp((t - 3.24) * 1.9);
  if (t > 3.24 && t !== lastT) network((t - 3.24) / 0.76);
  lastT = t;
}
function rotate(a, b) {
  turn = Math.max(-1, Math.min(1, a));
  tilt = Math.max(-0.57, Math.min(0.57, b));
  started = 0;
  lastT = -1;
  requestDraw();
}
function go(k) {
  rotate(0, 0);
  if (smooth) smooth.scrollTo(stops[k], { duration: 0.82 });
  else scrollTo({ top: stops[k], behavior: reduce.matches ? 'instant' : 'smooth' });
}
$('.actions .cta').addEventListener('click', (event) => {
  event.preventDefault();
  event.stopPropagation();
  go(1);
});
views.forEach((b, i) => (b.onclick = () => go(i)));
$('.reset').onclick = () => go(0);
instrument.addEventListener('keydown', (e) => {
  const delta = {
    ArrowLeft: [-0.12, 0],
    ArrowRight: [0.12, 0],
    ArrowUp: [0, -0.1],
    ArrowDown: [0, 0.1],
    Home: [-turn, -tilt],
  }[e.key];
  if (delta) {
    e.preventDefault();
    rotate(turn + delta[0], tilt + delta[1]);
  }
});
instrument.onpointerdown = (e) => {
  if (lastT >= 2.5) return;
  grab = [e.clientX, e.clientY, turn, tilt];
  instrument.setPointerCapture(e.pointerId);
};
instrument.onlostpointercapture = () => {
  grab = null;
};
instrument.onpointermove = (e) => {
  if (grab) {
    rotate(
      grab[2] + ((e.clientX - grab[0]) * 3) / instrument.clientWidth,
      grab[3] + ((e.clientY - grab[1]) * 3) / instrument.clientHeight,
    );
  }
};
addEventListener(
  'pointermove',
  (e) => {
    if (e.pointerType !== 'mouse' || reduce.matches || scrollY > end) return;
    tx = (e.clientX / innerWidth) * 2 - 1;
    ty = (e.clientY / innerHeight) * 2 - 1;
    requestDraw();
  },
  { passive: true },
);
addEventListener('scroll', requestDraw, { passive: true });
addEventListener('resize', layout);
document.fonts.ready.then(layout);
layout();
import('./scene.js')
  .then(({ makeScene }) => {
    const gpu = makeScene(host, maps);
    if (!gpu) return;
    render = gpu;
    lastT = -1;
    started = scrollY < 10 ? performance.now() : 0;
    requestDraw();
    host.firstChild.addEventListener('webglcontextlost', () => {
      host.replaceChildren(drawing);
      render = software;
      lastT = -1;
      requestDraw();
    });
  })
  .catch(() => {
    /* Software rendering stays available without WebGL. */
  });

function menu(open) {
  $('.anchors').classList.toggle('open', open);
  $('.menu').setAttribute('aria-expanded', String(open));
  $('.menu').textContent = open ? '×' : '☰';
}
$('.menu').onclick = () => menu(!$('.anchors').classList.contains('open'));
$('.site-bar').addEventListener('click', (e) => {
  if (e.target.closest('a')) menu(false);
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') menu(false);
});

function example(count) {
  const data = lesson(count);
  const tiles = data.neighbours.map((n, i) => {
    const tile = document.createElement('div');
    tile.classList.toggle('other', i >= count);
    tile.append(gridImage(i), i < count ? 'CNV ✓' : 'NORMAL ×');
    return tile;
  });
  $('.matches').replaceChildren(...tiles);
  $('#continue').href = './?example=' + count + '#single';
  all('.switch button').forEach((b, i) => b.setAttribute('aria-pressed', String(count === 2 + i * 2)));
  $('.outcome').classList.toggle('auto', count === 4);
  $('.outcome h3').textContent = data.verdict;
  $('.outcome p').textContent = data.reason;
  if (!reduce.matches)
    $('.outcome').animate(
      [
        { opacity: 0.5, transform: 'translateY(7px)' },
        { opacity: 1, transform: 'none' },
      ],
      { duration: 260 },
    );
}
all('.switch button').forEach((button, i) => (button.onclick = () => example(i ? 4 : 2)));
example(2);
const pictures = [
  '<g fill="none" stroke="#ae3d20"><rect x="65" y="26" width="110" height="88" rx="5"/>' +
    Array.from(
      { length: 9 },
      (_, i) => '<path transform="translate(0 ' + i * 3 + ')" d="M66 55 Q91 45 111 61 T174 48"/>',
    ).join('') +
    '</g>',
  Array.from(
    { length: 10 },
    (_, i) =>
      '<rect x="' +
      (39 + (i % 5) * 34) +
      '" y="' +
      (i < 5 ? 38 : 76) +
      '" width="28" height="25" rx="4" fill="' +
      ([1, 3, 5, 6].includes(i) ? '#c47a38' : '#27594d') +
      '"/>',
  ).join(''),
  Array.from(
    { length: 24 },
    (_, i) =>
      '<rect x="' +
      (51 + (i % 6) * 24) +
      '" y="' +
      (24 + Math.floor(i / 6) * 24) +
      '" width="20" height="20" rx="2" fill="#27594d" opacity="' +
      (0.18 + ((i * 7) % 13) / 16) +
      '"/>',
  ).join(''),
];
all('.preview').forEach(
  (box, i) => (box.innerHTML = '<svg viewBox="0 0 240 140">' + pictures[i] + '</svg>'),
);

if (window.gsap && window.ScrollTrigger) {
  gsap.registerPlugin(ScrollTrigger);
  const media = gsap.matchMedia();
  media.add('(min-width:761px) and (prefers-reduced-motion:no-preference)', () => {
    if (!window.Lenis) return;
    smooth = new Lenis({ anchors: true, autoRaf: true, lerp: 0.15 });
    smooth.on('scroll', ScrollTrigger.update);
    return () => {
      smooth.destroy();
      smooth = null;
    };
  });
  media.add('(prefers-reduced-motion: no-preference)', () => {
    for (const el of all('.reveal,.stagger,.experiment,.frame,.outcome')) {
      gsap.from(el, {
        opacity: 0,
        y: 23,
        duration: 0.58,
        ease: 'power2.out',
        scrollTrigger: { trigger: el, start: 'top 97%', once: true },
      });
    }
    for (const h of all('.chapter h2')) {
      gsap.from(h, {
        y: 34,
        opacity: 0.25,
        clipPath: 'inset(0 0 54%)',
        ease: 'power1.out',
        scrollTrigger: { trigger: h, start: 'top 97%', end: 'top 74%', scrub: true },
      });
    }
  });
}
reduce.addEventListener('change', layout);
new ResizeObserver(layout).observe(document.body);
fetch('/api/metrics')
  .then((r) => r.json())
  .then((data) => {
    if (data.models?.length)
      $('#run-state').textContent =
        data.models.length + ' models · ' + data.datasets.length + ' datasets with saved runs';
  })
  .catch(() => {});
