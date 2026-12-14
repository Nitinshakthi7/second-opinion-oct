"use strict";
// Made-up grids for the illustration. Not scans, not model output.
// Each canvas.px is 28x28; CSS scales it up with sharp pixels. A fixed seed per canvas
// (data-seed) gives the same picture on every load. The shared row pattern makes the
// "neighbours" look alike; the noise makes each one different.
function drawGrid(canvas, seed) {
  const ctx = canvas.getContext("2d");
  let s = seed;
  const rand = () => (s = (s * 16807) % 2147483647) / 2147483647;   // Park-Miller generator
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = Math.min(1, Math.max(0, 0.35 + 0.4 * Math.sin(y / 4) + (rand() - 0.5) * 0.3));
      const g = Math.round(v * 255);
      ctx.fillStyle = `rgb(${g}, ${g}, ${g})`;
      ctx.fillRect(x, y, 1, 1);
    }
  }
}

document.querySelectorAll("canvas.px").forEach((c) => drawGrid(c, Number(c.dataset.seed)));
