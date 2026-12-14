// Shared press feedback. Page navigation uses the native cross-document transition.
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
document.addEventListener('pointerdown', (event) => {
  const button = event.target.closest('.cta,.btn,.pill,.controls button');
  if (!button || button.disabled || reduced.matches) return;
  const box = button.getBoundingClientRect();
  const ring = document.createElement('i');
  ring.className = 'pulse';
  const size = Math.max(box.width, box.height) * 2;
  Object.assign(ring.style, {
    left: event.clientX - box.left + 'px',
    top: event.clientY - box.top + 'px',
    width: size + 'px',
    height: size + 'px',
    transformOrigin: '0 0',
  });
  button.append(ring);
  setTimeout(() => ring.remove(), 600);
});
function blink() {
  const mark = document.querySelector('.brand img,.home img');
  if (!mark || reduced.matches) return;
  mark.animate(
    [
      { transform: 'scaleY(1)' },
      { transform: 'scaleY(.08) rotate(40deg)' },
      { transform: 'scaleY(1) rotate(90deg)' },
    ],
    { duration: 470, easing: 'ease-in-out' },
  );
}
document.querySelector('.brand,.home')?.addEventListener('click', blink);
addEventListener('pageshow', blink);
let away = false;
if (document.querySelector('.brand'))
  addEventListener(
    'scroll',
    () => {
      if (scrollY > innerHeight * 0.6) away = true;
      if (away && scrollY < 2) {
        away = false;
        blink();
      }
    },
    { passive: true },
  );
