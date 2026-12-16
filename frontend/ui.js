'use strict';
// Plain JavaScript, no libraries. All text from the server goes in with
// textContent (through h() below), never as HTML, so it cannot inject markup.

export const $ = (sel) => document.querySelector(sel);

// Make an element: h("div", {class: "x"}, child, "text", ...). Strings become text nodes.
export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (key === 'class') el.className = val;
    else if (key.startsWith('on')) el.addEventListener(key.slice(2), val);
    else if (val !== null && val !== undefined && val !== false)
      el.setAttribute(key, val === true ? '' : val);
  }
  for (const kid of kids.flat()) {
    if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
  }
  return el;
}

// Ask the server. On an error status, throw an Error that carries .status.
export async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try {
    body = await res.json();
  } catch (e) {
    /* the reply had no JSON */
  }
  if (!res.ok) {
    const err = new Error((body && body.detail) || res.statusText);
    err.status = res.status;
    throw err;
  }
  return body;
}

export const motion = matchMedia('(prefers-reduced-motion:no-preference)');
export const pct = (n) => (n == null ? '—' : (n * 100).toFixed(1) + '%');
export const button = (label, onclick, cls = 'pill') =>
  h('button', { type: 'button', class: cls, onclick }, label);
export function animateIn(node) {
  if (motion.matches)
    node.animate(
      [
        { opacity: 0.35, transform: 'translateY(10px)' },
        { opacity: 1, transform: 'none' },
      ],
      { duration: 240, easing: 'ease-out' },
    );
}
export function download(name, contents, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([contents], { type }));
  const a = h('a', { download: name, href: url });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
export function selectOptions(el, options, initial) {
  el.replaceChildren(...options.map(([key, label]) => h('option', { value: key }, label)));
  if (initial != null) el.value = String(initial);
}
