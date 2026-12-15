// Formatting and DOM helpers shared by every part of the page. Times are Chicago time (CT).
// Pure functions remain free of top-level browser globals so Node.js ScriptTests run cleanly.

const ZONE = 'America/Chicago';
const timeFmt = new Intl.DateTimeFormat('en-US', { timeZone: ZONE, hour: 'numeric', minute: '2-digit' });
const dayFmt = new Intl.DateTimeFormat('en-US', { timeZone: ZONE, month: 'short', day: 'numeric' });
const dayKey = new Intl.DateTimeFormat('en-CA', { timeZone: ZONE, year: 'numeric', month: '2-digit', day: '2-digit' });

export const THEME_OPTIONS = ['Day', 'Night', 'Temple'];

export function normalizeTheme(raw) {
  const lower = String(raw || '').toLowerCase();
  if (lower === 'night' || lower === 'temple') return lower;
  return 'day';
}

export function themeToLabel(theme) {
  const t = normalizeTheme(theme);
  return t.charAt(0).toUpperCase() + t.slice(1);
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val === undefined || val === null || val === false) continue;
    if (key === 'class') node.className = val;
    else if (key === 'text') node.textContent = val;
    else if (key === 'dataset') Object.assign(node.dataset, val);
    else if (key.startsWith('on') && typeof val === 'function') node.addEventListener(key.slice(2), val);
    else node.setAttribute(key, val === true ? '' : val);
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val === undefined || val === null || val === false) continue;
    if (key === 'text') node.textContent = val;
    else node.setAttribute(key, val);
  }
  for (const child of children.flat()) if (child) node.append(child);
  return node;
}

const ICONS = {
  check: 'M3.5 8.5l3 3 6-7',
  cross: 'M4 4l8 8M12 4l-8 8',
  dash: 'M4 8h8',
  alert: 'M8 2.5l6 10.5H2zM8 6.5v3.2M8 11.4v.2',
  info: 'M8 7.2v4M8 4.8v.2M14 8A6 6 0 1 1 2 8a6 6 0 0 1 12 0z',
  down: 'M8 2.5v8M4.5 7.5L8 11l3.5-3.5M3 13.5h10',
  left: 'M9.5 3.5L5 8l4.5 4.5',
  right: 'M6.5 3.5L11 8l-4.5 4.5',
  last: 'M4.5 3.5L9 8l-4.5 4.5M11.5 3.5v9',
  out: 'M9 3h4v4M13 3L7.5 8.5M11 9.5V13H3V5h3.5',
  clock: 'M8 4.5V8l2.3 1.6M14 8A6 6 0 1 1 2 8a6 6 0 0 1 12 0z',
  plus: 'M8 3.5v9M3.5 8h9',
  minus: 'M3.5 8h9',
  search: 'M7.2 12.4a5.2 5.2 0 1 1 0-10.4 5.2 5.2 0 0 1 0 10.4zM11 11l3 3',
};

export function icon(name, label) {
  return svg('svg', { viewBox: '0 0 16 16', class: `icon icon-${name}`, width: 16, height: 16,
    fill: 'none', stroke: 'currentColor', 'stroke-width': 1.7, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    role: label ? 'img' : null, 'aria-label': label || null, 'aria-hidden': label ? null : 'true' },
  svg('path', { d: ICONS[name] || ICONS.dash }));
}

export function clockCT(iso) {
  if (!iso) return '';
  const date = iso instanceof Date ? iso : new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  const sameDay = dayKey.format(date) === dayKey.format(new Date());
  return (sameDay ? '' : `${dayFmt.format(date)}, `) + `${timeFmt.format(date)} CT`;
}

export function ago(iso) {
  if (!iso) return '';
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  if (!Number.isFinite(seconds)) return '';
  if (seconds < 45) return 'just now';
  return `${duration(seconds)} ago`;
}

export function duration(seconds) {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return '';
  if (seconds < 90) return `${Math.round(seconds)} s`;
  const minutes = seconds / 60;
  if (minutes < 90) return `${minutes < 10 ? minutes.toFixed(1) : Math.round(minutes)} min`;
  const hours = minutes / 60;
  if (hours < 48) return `${hours.toFixed(1)} h`;
  return `${Math.round(hours / 24)} days`;
}

export function isNumber(x) {
  return typeof x === 'number' && Number.isFinite(x);
}

export function value(x, digits = 4) {
  if (x === null || x === undefined || Number.isNaN(x)) return '–';
  if (x === 0) return '0';
  const abs = Math.abs(x);
  if (abs >= 1e5) return Math.round(x).toLocaleString('en-US');
  if (abs >= 0.0001 && abs < 1e5) {
    const text = x.toPrecision(digits);
    return text.includes('e') ? Number(text).toString() : String(Number(text));
  }
  const [mantissa, exponent] = x.toExponential(digits - 1).split('e');
  return `${Number(mantissa)}×10${superscript(Number(exponent))}`;
}

export function plain(x, digits = 3) {
  if (x === null || x === undefined || Number.isNaN(x)) return '–';
  if (x === 0) return '0';
  const abs = Math.abs(x);
  if (abs >= 1e5) return Math.round(x).toLocaleString('en-US');
  if (abs < 1e-9) return value(x, digits);
  const decimals = Math.max(0, digits - 1 - Math.floor(Math.log10(abs)));
  const text = x.toFixed(Math.min(decimals, 12));
  const trimmed = text.includes('.') ? text.replace(/0+$/, '').replace(/\.$/, '') : text;
  return trimmed.replace('-', '−');
}

export function against(x, base) {
  if (!isNumber(x) || !isNumber(base) || base === 0) return null;
  const ratio = x / base;
  if (ratio >= 2) return { text: `${ratio >= 10 ? Math.round(ratio) : ratio.toFixed(1)}×`, side: 'above', ratio };
  const pct = Math.abs(ratio - 1) * 100;
  const text = `${pct >= 10 ? Math.round(pct) : pct.toFixed(1).replace(/\.0$/, '')}%`;
  if (Math.abs(ratio - 1) < 0.0005) return { text: 'level with', side: 'level', ratio };
  return { text, side: ratio < 1 ? 'below' : 'above', ratio };
}

export function percent(fraction, digits = 1) {
  if (!isNumber(fraction)) return '–';
  const pct = fraction * 100;
  return `${Math.abs(pct) >= 10 ? Math.round(pct) : pct.toFixed(digits).replace(/\.0$/, '')}%`;
}

export function full(x) {
  if (x === null || x === undefined) return '–';
  return String(x);
}

export function count(x) {
  if (x === null || x === undefined) return '–';
  return Number(x).toLocaleString('en-US');
}

export function bytes(n) {
  if (!Number.isFinite(n)) return '–';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1000 && i < units.length - 1) { n /= 1000; i += 1; }
  return `${n < 10 && i > 0 ? n.toFixed(1) : Math.round(n)} ${units[i]}`;
}

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
function superscript(n) {
  return String(n).split('').map((c) => SUP[c] ?? c).join('');
}

export function shortHash(hex) {
  return hex ? `${hex.slice(0, 12)}…${hex.slice(-6)}` : '–';
}

export function runLabel(name, root) {
  if (!name) return '';
  if (root && name !== root && name.startsWith(root)) return name.slice(root.length).replace(/^[-_.]+/, '');
  return name;
}

export function shortRun(name, root) {
  if (!name) return '';
  if (name === root) return name.split('-').slice(-2).join('-');
  return runLabel(name, root);
}

const TOKEN_WORDS = {
  io: 'I/O',
  bf16: 'BF16',
  fp16: 'FP16',
  f32: 'F32',
  dtw: 'DTW',
  svd: 'SVD',
  gpu: 'GPU',
  cpu: 'CPU',
  ple: 'PLE',
  loo: 'LOO',
  cv: 'CV',
  dna: 'DNA',
  prechoice: 'Pre-Choice',
  clean60: 'Clean 60',
  '69core': '69-Core',
  livediff: 'Live-Diff',
  multipass: 'Multi-Pass',
  deadzone: 'Deadzone',
  layerwise: 'Layerwise',
  subspace: 'Subspace',
  h0: 'H0',
  h1: 'H1',
  b1: 'B1',
  b2: 'B2',
};

function humanWord(part) {
  const lower = part.toLowerCase();
  if (TOKEN_WORDS[lower]) return TOKEN_WORDS[lower];
  const cont = /^cont(\d+)$/i.exec(part);
  if (cont) return `Cont ${cont[1]}`;
  const iter = /^iter(\d+)$/i.exec(part);
  if (iter) return `Iter ${iter[1]}`;
  const pass = /^pass(\d+)$/i.exec(part);
  if (pass) return `Pass ${pass[1]}`;
  const ver = /^v(\d+[a-z]?)$/i.exec(part);
  if (ver) return `v${ver[1]}`;
  if (/^\d+$/.test(part)) return part;
  return part.charAt(0).toUpperCase() + part.slice(1);
}

export function humanName(slug) {
  if (!slug) return '';
  const parts = String(slug).split(/[-_]+/).filter(Boolean);
  if (!parts.length) return String(slug);
  const words = [];
  parts.forEach((part, idx) => {
    const formatted = humanWord(part);
    if (idx > 1 && /^Cont \d+$/.test(formatted)) {
      words.push('·', formatted);
    } else {
      words.push(formatted);
    }
  });
  return words.join(' ');
}

export function humanShortRun(name, root) {
  if (!name) return '';
  const parts = String(name).split(/[-_]+/).filter(Boolean);
  if (!root || name === root) {
    const n = parts.length;
    if (n >= 3 && parts[n - 3].toLowerCase() === 'stage' && /^v\d+/i.test(parts[n - 1])) {
      return humanName(parts.slice(-3).join('-'));
    }
    return humanName(parts.slice(-2).join('-'));
  }
  if (name.startsWith(root)) {
    const rest = name.slice(root.length).replace(/^[-_.]+/, '');
    if (rest) return humanName(rest);
  }
  const rootParts = String(root).split(/[-_]+/).filter(Boolean);
  let shared = 0;
  while (shared < parts.length && shared < rootParts.length && parts[shared].toLowerCase() === rootParts[shared].toLowerCase()) {
    shared += 1;
  }
  const tail = shared > 0 && shared < parts.length ? parts.slice(shared) : parts.slice(-2);
  return humanName(tail.join('-'));
}

export function plural(n, word, many = `${word}s`) {
  return `${n} ${n === 1 ? word : many}`;
}

export function answerState(answer) {
  const a = answer || {};
  if (!a.available && !a.descent_op) return 'unknown';
  if (a.descent_op !== '+' && a.descent_op !== '-') return 'unread';
  if (a.descent_op === '-') return 'subtracts';
  const exact = a.descent_result_j === a.correct_descent_j && a.available_j === a.correct_available_j
    && a.verdict === a.correct_verdict && a.correct_descent_j !== null && a.correct_descent_j !== undefined;
  return exact ? 'exact' : 'adds';
}

export function descentText(answer) {
  const a = answer || {};
  if (a.descent_op !== '+' && a.descent_op !== '-') return null;
  return `${a.initial_ke_j} ${a.descent_op === '-' ? '−' : '+'} ${a.descent_drop_j} = ${a.descent_result_j} J`;
}
