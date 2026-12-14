// Procedural textures for the optical model. All coordinates are in a unit disc.
function generator(seed) {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}
const TAU = Math.PI * 2;
function disc(size) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const c = canvas.getContext('2d');
  c.scale(size / 2, size / 2);
  c.translate(1, 1);
  return c;
}
function wash(c, stops, x = 0, y = 0, radius = 1) {
  const g = c.createRadialGradient(x, y, 0, x, y, radius);
  for (const [p, color] of stops) g.addColorStop(p, color);
  c.fillStyle = g;
  c.fillRect(-1, -1, 2, 2);
}
function dotted(c, x, y, radius, color) {
  c.beginPath();
  c.arc(x, y, radius, 0, TAU);
  c.fillStyle = color;
  c.fill();
}

export function iris(size) {
  const c = disc(size),
    rand = generator(871);
  const { sin, cos, pow } = Math;
  wash(c, [
    [0, '#0b0806'],
    [0.32, '#22140e'],
    [0.39, '#904019'],
    [0.51, '#d88f46'],
    [0.72, '#844120'],
    [0.88, '#502811'],
    [0.97, '#21130b'],
    [1, '#21130b00'],
  ]);
  // Bundles of fibres share an irregular spine and fork toward the limbus.
  for (let i = 0; i < 680; i++) {
    const a = rand() * TAU,
      light = 0.58 + 0.25 * cos(2 * a + 1.72) + 0.17 * sin(7 * a);
    const rim = 0.49 + 0.032 * sin(a * 13) + 0.02 * sin(a * 32) + 0.014 * cos(a * 65) + 0.012 * rand();
    const bend = 0.15 * (rand() - 0.5),
      twist = rand() - 0.5,
      jitter = rand() * 8;
    const luminous = rand() > 0.32;
    const tone = rand() < 0.12 ? '255,240,189' : rand() < 0.48 ? '255,191,99' : '211,122,45';
    for (let j = 0; j < 19; j++) {
      const shift = (rand() - 0.5) * 0.04,
        wobble = rand() * 0.015;
      const start = j < 8 ? 0.315 + rand() * 0.034 : rim + rand() * 0.16 - 0.1;
      const end = j < 6 ? rim + rand() * 0.07 : 0.79 + rand() * 0.18;
      c.beginPath();
      for (let k = 0; k <= 24; k++) {
        const r = start + ((end - start) * k) / 24;
        const b =
          a +
          shift +
          bend * (r - 0.5) +
          sin(16 * r + jitter) * 0.027 * twist +
          sin(35 * r + jitter) * wobble * 0.32 +
          sin(73 * r + j) * 0.0015 +
          (rand() - 0.5) * 0.004;
        c.lineTo(r * cos(b), r * sin(b));
      }
      const bright = luminous && j > 3 && rand() > 0.25;
      c.lineWidth = j === 0 ? 0.018 : 0.0006 + 0.003 * pow(rand(), 3);
      c.strokeStyle = bright
        ? 'rgba(' + tone + ',' + (0.1 + rand() * 0.53 * light) + ')'
        : 'rgba(29,12,4,' + (0.1 + rand() * 0.59) + ')';
      c.stroke();
    }
  }
  // Irregular collarette, pigment flecks and outer contraction furrows.
  for (let i = 0; i < 14500; i++) {
    const a = TAU * rand(),
      r =
        0.49 +
        0.032 * sin(a * 13) +
        0.02 * sin(a * 32) +
        0.014 * cos(a * 65) +
        (rand() - 0.5) * pow(rand(), 2) * 0.84;
    if (r < 0.328) continue;
    dotted(
      c,
      cos(a) * r,
      sin(a) * r,
      0.0004 + 0.004 * pow(rand(), 5),
      rand() > 0.35 ? '#ffe1a367' : '#251208a8',
    );
  }
  for (let i = 0; i < 160; i++) {
    const a = rand() * TAU;
    c.beginPath();
    c.arc(0.03 * sin(a), 0.03 * cos(a), 0.72 + rand() * 0.24, a, a + 0.08 + rand() * 0.6);
    c.strokeStyle = i % 3 ? '#2c130359' : '#ffdf943b';
    c.lineWidth = 0.001 + rand() * 0.003;
    c.stroke();
  }
  wash(c, [
    [0, '#0b0806'],
    [0.308, '#0b0806'],
    [0.324, '#24180c'],
    [0.349, '#3416004d'],
    [0.43, '#00000000'],
    [0.79, '#65331215'],
    [0.93, '#21130957'],
    [1, '#160e0b'],
  ]);
  c.globalCompositeOperation = 'screen';
  wash(
    c,
    [
      [0, '#ffe6b33c'],
      [1, '#ffb75100'],
    ],
    -0.39,
    -0.5,
    0.62,
  );
  wash(
    c,
    [
      [0, '#ffb55838'],
      [1, '#ffc55a00'],
    ],
    0.37,
    0.49,
    0.55,
  );
  c.globalCompositeOperation = 'destination-in';
  wash(c, [
    [0, 'black'],
    [0.976, 'black'],
    [1, 'transparent'],
  ]);
  return c.canvas;
}

export function retina(size) {
  const c = disc(size),
    rand = generator(2934);
  wash(c, [
    [0, '#92372c'],
    [0.65, '#b44d30'],
    [0.91, '#5b2120'],
    [1, 'transparent'],
  ]);
  wash(
    c,
    [
      [0, '#411828'],
      [1, 'transparent'],
    ],
    -0.24,
    0.02,
    0.29,
  );
  for (let i = 0; i < 35000; i++) {
    const x = rand() * 2 - 1,
      y = rand() * 2 - 1;
    if (x * x + y * y < 0.88) dotted(c, x, y, 0.001 + rand() * 0.011, i % 2 ? '#ff995424' : '#32001922');
  }
  wash(
    c,
    [
      [0, '#ffefba'],
      [0.53, '#ffb36c'],
      [1, 'transparent'],
    ],
    0.36,
    0,
    0.19,
  );
  function branch(x, y, a, w, n) {
    for (let i = 0; i < 19; i++) {
      const dx = 0.05 * Math.cos(a),
        dy = 0.05 * Math.sin(a);
      c.beginPath();
      c.moveTo(x, y);
      c.quadraticCurveTo(x + dx * 0.5 + 0.008 * rand(), y + dy * 0.5, (x += dx), (y += dy));
      if (x * x + y * y > 0.91) break;
      c.strokeStyle = '#490e21ac';
      c.lineCap = 'round';
      c.lineWidth = w;
      c.stroke();
      c.lineWidth = w * 0.29;
      c.strokeStyle = '#ef924f88';
      c.stroke();
      if (n && i % 4 === 2)
        branch(x, y, a + (rand() > 0.5 ? 1 : -1) * (0.35 + rand() * 0.61), w * 0.44, n - 1);
      w *= 0.932;
      a += 0.46 * (rand() - 0.5) + (n === 3 ? Math.sign(y) * 0.105 : 0);
    }
  }
  for (const d of [-1, 1]) for (const a of [0.37, 1.22, 1.65, 2.38]) branch(0.36, 0, d * a, 0.021, 3);
  return c.canvas;
}

// An illustrative OCT section, synthesized separately from the real dataset example.
export function section(size) {
  const c = disc(size),
    rand = generator(237);
  c.fillStyle = '#241b17';
  c.fillRect(-1, -1, 2, 2);
  for (let i = 0; i < size; i++) {
    const x = (i * 2) / size - 1;
    const y = 0.18 * Math.exp(-22 * x * x) + 0.13 * Math.sin(x * 3.3) - 0.18 * x * x;
    for (let j = 0; j < 240; j++) {
      const z = j / 240;
      const v =
        (0.08 + 0.59 * Math.pow(Math.cos(z * 15), 10) + 0.28 * Math.pow(Math.sin(z * 6), 4)) * rand();
      c.fillStyle = 'rgba(255,230,182,' + v + ')';
      c.fillRect(x, y + (z - 0.5) * (0.78 - 0.28 * Math.exp(-14 * x * x)), 2 / size, 0.005);
    }
  }
  return c.canvas;
}
