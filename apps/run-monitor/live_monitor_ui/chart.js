// Stitched multi-lane trajectory figure rendered on the dark --bench-screen (#071f21) surface.
// Preserves pure geometry helpers (spread, tickLabel, LANES) free of top-level browser globals for Node tests.

import {
  el, svg, plain, value, count, against, clockCT, humanName, humanShortRun, isNumber, answerState, descentText,
} from './format.js';

export const LANES = [
  { key: 'loss', metric: 'l_trace', title: 'Whole-trace loss', sub: 'solid measured · dashed carried',
    series: [{ key: 'combined_carried', pen: 'total' }, { key: 'l_trace', pen: 'trace' }], height: 212, zone: 'start' },
  { key: 'sign', metric: 'signed_error', title: 'Pre-choice margin', sub: 'target 0',
    series: [{ key: 'signed_error', pen: 'sign' }], height: 156, linear: true, zone: 'sign-change' },
  { key: 'events', title: 'Corroboration & written sign', sub: 'matcher status and read-only answer sign', height: 56 },
];

const BAND = 26;
const BAND_GAP = 18;
const LANE_HEAD = 28;
const LANE_GAP = 28;
const AXIS = 30;
const PILL_H = 22;
const PILL_GAP = 6;
const PILL_LEAD = 14;
const PILL_PAD = 18;
const PILL_ARROW = 12;

const usable = (v, positive) => isNumber(v) && (!positive || v > 0);

function logTicks(lo, hi) {
  const out = [];
  for (let k = Math.floor(Math.log10(lo)); k <= Math.ceil(Math.log10(hi)); k += 1) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** k;
      if (v >= lo && v <= hi) out.push(v);
    }
  }
  return out.length > 7 ? out.filter((v) => /^1|^5/.test(v.toExponential())) : out;
}

function linearTicks(lo, hi, target = 4) {
  const raw = (hi - lo) / target;
  if (!(raw > 0)) return [lo];
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * base).find((s) => s >= raw) ?? raw;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) {
    out.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(12)));
  }
  return out;
}

export function tickLabel(v) { return v === 0 ? '0' : plain(v, 3); }

export function spread(items, top, bottom, gap) {
  const sorted = [...items].sort((a, b) => a.want - b.want);
  let floor = top;
  for (const item of sorted) {
    item.y = Math.max(item.want, floor);
    floor = item.y + gap;
  }
  let ceiling = bottom;
  for (let i = sorted.length - 1; i >= 0; i -= 1) {
    sorted[i].y = Math.min(sorted[i].y, ceiling);
    ceiling = sorted[i].y - gap;
  }
  return sorted;
}

function compactRefName(ref) {
  const raw = ref.short || ref.label || '';
  if (/checkpoint\s*390/i.test(raw)) return 'Ckpt 390';
  if (/sign\s*change/i.test(raw)) return 'Sign 0';
  return raw.length > 9 ? `${raw.slice(0, 8)}…` : raw;
}

export function buildChartTipNodes(step, lineage) {
  const root = lineage?.runs?.[0]?.name;
  const when = `${humanShortRun(step.run, root)} · upd ${step.generation} · ${clockCT(step.measured_at)}`;
  const rows = el('div', { class: 'tip-rows' });
  const row = (pen, name, text, muted) => rows.append(
    pen ? el('span', { class: 'key', 'data-pen': pen }) : el('span', {}),
    el('span', { class: 'tip-name' }, name),
    el('span', { class: `tip-val${muted ? ' is-muted' : ''}` }, text),
  );
  if (isNumber(step.l_trace)) row('trace', 'L_trace', value(step.l_trace, 5));
  if (isNumber(step.combined_carried)) row('total', 'Carried total', value(step.combined_carried, 5));
  if (isNumber(step.signed_error)) row('sign', 's_pre', value(step.signed_error, 5));
  else if (step.corroborated === 0) row('sign', 's_pre', `charged (${plain(step.carried_charge, 3)})`, true);
  if (isNumber(step.l_pre)) row(null, 'L_pre', value(step.l_pre, 5));
  if (step.outside !== null && step.outside !== undefined) row(null, 'Outside tol.', count(step.outside));
  if (step.changed_values !== null && step.changed_values !== undefined) row(null, 'Changed BF16', count(step.changed_values));

  const parts = [
    el('div', { class: 'tip-head' },
      el('span', { class: 'tip-step' }, `Step ${step.step}`),
      el('span', { class: 'tip-when' }, when)),
    rows,
  ];
  const start = (lineage?.references || []).find((r) => r.id === 'start');
  const firstStep = lineage?.steps?.[0]?.step;
  const rel = start && isNumber(step.l_trace) && step.step !== firstStep ? against(step.l_trace, start.value) : null;
  const notes = [];
  if (rel && rel.side !== 'level') {
    notes.push(el('span', { 'data-tone': rel.side === 'below' ? 'good' : 'watch' },
      `${rel.text} ${rel.side} ${(start.short || 'start').toLowerCase()}`));
  }
  const eq = descentText(step.answer);
  if (eq) {
    const st = answerState(step.answer);
    const tone = st === 'exact' ? 'good' : st === 'adds' ? 'watch' : 'bad';
    notes.push(el('span', { 'data-tone': tone }, `${eq} · ${step.answer?.verdict ?? '—'}`));
  }
  if (notes.length) parts.push(el('div', { class: 'tip-note' }, notes));
  return parts;
}

export class StripChart {
  constructor(host, { onSelect, tip } = {}) {
    this.host = host;
    this.onSelect = onSelect;
    this.tipContent = tip;
    this.data = null;
    this.hovered = null;
    this.selected = null;
    this.width = 0;
    this.options = { scale: 'log', range: 'goals' };
    this.tip = el('div', { class: 'tip', role: 'status', 'data-show': 'false' });
    this.measureContext = document.createElement('canvas').getContext('2d');
    this.resizer = new ResizeObserver(() => {
      const width = Math.round(this.host.clientWidth);
      if (width && width !== this.width) this.render();
    });
    this.resizer.observe(host);

    this._onPointerMove = (event) => {
      if (event.pointerType !== 'touch') this.hover(this.stepAt(event));
    };
    this._onPointerLeave = () => this.hover(null);
    this._onClick = (event) => {
      const step = this.stepAt(event);
      if (step !== null) this.select(step, true);
    };
    this._onKeyDown = (event) => this.key(event);
    this._onFocus = () => {
      if (host.matches(':focus-visible')) this.showTip(this.selected);
    };
    this._onBlur = () => {
      if (this.hovered === null) this.showTip(null);
    };

    host.addEventListener('pointermove', this._onPointerMove);
    host.addEventListener('pointerleave', this._onPointerLeave);
    host.addEventListener('click', this._onClick);
    host.addEventListener('keydown', this._onKeyDown);
    host.addEventListener('focus', this._onFocus);
    host.addEventListener('blur', this._onBlur);
  }

  destroy() {
    this.resizer.disconnect();
    this.host.removeEventListener('pointermove', this._onPointerMove);
    this.host.removeEventListener('pointerleave', this._onPointerLeave);
    this.host.removeEventListener('click', this._onClick);
    this.host.removeEventListener('keydown', this._onKeyDown);
    this.host.removeEventListener('focus', this._onFocus);
    this.host.removeEventListener('blur', this._onBlur);
  }

  setOptions(options) {
    const changed = Object.entries(options).some(([k, v]) => this.options[k] !== v);
    if (!changed) return;
    this.options = { ...this.options, ...options };
    this.render();
  }

  update(lineage) {
    this.data = lineage;
    if (!lineage) return;
    const steps = lineage.steps.map((s) => s.step);
    if (this.selected === null || !steps.includes(this.selected)) this.selected = steps.at(-1) ?? null;
    this.render();
  }

  get steps() { return this.data ? this.data.steps : []; }

  textWidth(text, weight = 500) {
    const family = getComputedStyle(this.host).fontFamily || 'monospace';
    const size = weight === 600 ? this.titleSize : this.tickSize;
    this.measureContext.font = `${weight} ${size}px ${family}`;
    return this.measureContext.measureText(text).width;
  }

  references(lane) {
    return (this.data.references || []).filter((r) => r.metric === lane.metric && isNumber(r.value));
  }

  scaleFor(lane) {
    const log = !lane.linear && this.options.scale === 'log';
    const values = this.steps.flatMap((s) => lane.series.map((p) => s[p.key])).filter((v) => usable(v, log));
    if (!values.length) return null;
    const refs = this.references(lane).map((r) => r.value).filter((v) => usable(v, log));
    const all = this.options.range === 'goals' ? values.concat(refs) : values;
    let lo = Math.min(...all);
    let hi = Math.max(...all);
    const span = lane.bottom - lane.top;
    if (log) {
      const pad = Math.max(1.12, (hi / lo) ** 0.06);
      lo /= pad;
      hi *= pad;
      const y = (v) => lane.bottom - ((Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * span;
      let ticks = logTicks(lo, hi);
      if (ticks.length < 3) ticks = linearTicks(lo, hi).filter((v) => v > 0);
      return { lo, hi, y, ticks, log };
    }
    const pad = (hi - lo || Math.abs(hi) || 1) * 0.08;
    lo -= pad;
    hi += pad;
    const y = (v) => lane.bottom - ((v - lo) / (hi - lo)) * span;
    return { lo, hi, y, ticks: linearTicks(lo, hi), log };
  }

  render() {
    if (!this.data) return;
    const steps = this.steps;
    this.width = Math.max(220, Math.round(this.host.clientWidth) || 640);
    const W = this.width;
    const compact = W < 560;
    const micro = W < 420;

    const measured = LANES.filter((lane) => (lane.series
      ? steps.some((s) => lane.series.some((p) => isNumber(s[p.key])))
      : steps.some((s) => s.corroborated === 0 || s.corroborated === 1 || s.answer?.descent_op)));
    if (!measured.length) {
      this.lanes = null;
      this.host.replaceChildren(el('p', { class: 'lm-chart-empty' }, 'No measured steps yet in this lineage.'));
      return;
    }

    const wide = window.matchMedia('(min-width: 118.75rem)').matches;
    this.titleSize = wide ? 18 : 14;
    this.tickSize = wide ? 16 : 13;
    const scale = compact ? 0.8 : wide ? 1.2 : 1;
    let y = BAND + BAND_GAP;
    this.lanes = measured.map((lane) => {
      const height = lane.key === 'events' ? lane.height : Math.round(lane.height * scale);
      const box = { ...lane, top: y + LANE_HEAD, bottom: y + LANE_HEAD + height };
      y = box.bottom + LANE_GAP;
      return box;
    });
    const H = y - LANE_GAP + AXIS;
    this.height = H;
    for (const lane of this.lanes) lane.scale = lane.series ? this.scaleFor(lane) : null;

    const tickTexts = this.lanes.flatMap((lane) => (lane.scale ? lane.scale.ticks.map(tickLabel) : []));
    tickTexts.push('answer', 'match');
    const left = Math.ceil(Math.max(...tickTexts.map((t) => this.textWidth(t)))) + (micro ? 12 : 16);

    const pillText = (ref, mode) => {
      if (mode === 'micro') return compactRefName(ref);
      if (mode === 'short') return ref.short || ref.label;
      return `${ref.short || ref.label} ${plain(ref.value, 3)}`;
    };
    const allRefs = this.lanes.flatMap((lane) => (lane.scale ? this.references(lane) : []));
    const widest = (mode) => Math.max(0, ...allRefs.map((r) => this.textWidth(pillText(r, mode))));
    let pillMode = micro ? 'micro' : compact ? 'short' : 'full';
    let pillWidth = widest(pillMode);
    const pillRoom = (textW) => PILL_LEAD + Math.ceil(textW) + PILL_PAD + PILL_ARROW + 4;
    if (pillMode === 'full' && pillRoom(pillWidth) > W * 0.28) {
      pillMode = 'short';
      pillWidth = widest(pillMode);
    }
    if (pillMode === 'short' && pillRoom(pillWidth) > W * 0.34) {
      pillMode = 'micro';
      pillWidth = widest(pillMode);
    }
    const right = allRefs.length ? Math.min(Math.round(W * 0.38), pillRoom(pillWidth)) : 12;

    const x0 = left;
    const x1 = Math.max(x0 + 68, W - right);
    const first = steps.length ? steps[0].step : 0;
    const last = steps.length ? steps.at(-1).step : 1;
    const lo = first - 0.5;
    const hi = Math.max(last + 0.5, lo + 1);
    this.x = (s) => x0 + ((s - lo) / (hi - lo)) * (x1 - x0);
    this.invert = (px) => lo + ((px - x0) / (x1 - x0)) * (hi - lo);
    this.bounds = { x0, x1 };
    this.spacing = (x1 - x0) / (hi - lo);

    const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img',
      'aria-label': `Trajectory from step ${first} to step ${last}.` });
    root.append(svg('title', { text: `Steps ${first} to ${last}` }));
    for (const lane of this.lanes) root.append(this.frame(lane, first, last));
    root.append(this.runBand());
    for (const lane of this.lanes) {
      root.append(lane.key === 'events' ? this.eventLane(lane) : this.lane(lane, pillText, pillMode));
    }
    root.append(this.axis(first, last));
    this.cursorLayer = svg('g', { class: 'cursor', 'aria-hidden': 'true' });
    root.append(this.cursorLayer);
    this.host.replaceChildren(root, this.tip);
    this.drawCursor();
    if (this.hovered !== null) this.showTip(this.hovered);
  }

  frame(lane, first, last) {
    const { x0, x1 } = this.bounds;
    const g = svg('g', { 'aria-hidden': 'true' });
    g.append(svg('rect', { class: 'plot', x: x0, y: lane.top, width: x1 - x0, height: lane.bottom - lane.top, rx: 6 }));
    g.append(svg('text', { x: x0, y: lane.top - 10, class: 'lane-title', text: lane.title }));
    const titleWidth = this.textWidth(lane.title, 600) + 14;
    if (titleWidth + this.textWidth(lane.sub, 450) < x1 - x0) {
      g.append(svg('text', { x: x0 + titleWidth, y: lane.top - 10, class: 'lane-sub', text: lane.sub }));
    }
    const every = last - first > 120 ? 20 : last - first > 50 ? 10 : 5;
    for (let s = first; s <= last; s += 1) {
      if (s % every !== 0) continue;
      g.append(svg('line', { class: 'grid-v', x1: this.x(s), x2: this.x(s), y1: lane.top, y2: lane.bottom }));
    }
    return g;
  }

  runBand() {
    const { x0, x1 } = this.bounds;
    const g = svg('g', {});
    const runs = this.data.runs || [];
    const rootName = runs[0]?.name;
    const liveRun = this.data.status?.state === 'running' ? this.data.status.run : null;
    const segments = runs.map((run) => {
      const own = this.steps.filter((s) => s.run === run.name);
      return own.length
        ? { run, from: this.x(own[0].step - 0.5), to: this.x(own.at(-1).step + 0.5), first: own[0].step, last: own.at(-1).step }
        : null;
    }).filter(Boolean);
    segments.forEach((seg, index) => {
      const from = Math.max(x0, seg.from) + (index ? 1.5 : 0);
      const to = Math.min(x1, seg.to) - (index < segments.length - 1 ? 1.5 : 0);
      const join = (this.data.joins || []).find((j) => j.child === seg.run.name);
      const label = humanShortRun(seg.run.name, rootName);
      const describe = `${humanName(seg.run.name)}: steps ${seg.first}–${seg.last}` + (join
        ? `. Resumed at step ${join.child_offset}${join.remeasure ? ` (${join.remeasure.identical ? 'bit-exact baseline' : 'baseline mismatch'})` : ''}.` : '.');
      const group = svg('g', {}, svg('title', { text: describe }),
        svg('rect', { class: `run-seg${seg.run.name === liveRun ? ' is-live' : ''}`, x: from, y: 0.5, width: Math.max(2, to - from), height: BAND, rx: 6 }));
      const inset = join ? 16 : 10;
      const room = (index === segments.length - 1 ? this.width - 4 : to) - from - inset - 8;
      if (this.textWidth(label) <= room) {
        group.append(svg('text', { class: 'run-label', x: from + inset, y: BAND / 2 + 4.5, text: label }));
      }
      g.append(group);
    });
    for (const join of this.data.joins || []) {
      const sx = this.x(join.child_offset + 0.5);
      if (sx < x0 || sx > x1) continue;
      g.append(svg('line', { class: 'join-line', x1: sx, x2: sx, y1: BAND + 2, y2: this.lanes.at(-1).bottom }));
      const bad = join.remeasure ? !join.remeasure.identical : join.offsets_agree === false;
      const label = humanShortRun(join.child, rootName);
      const text = join.remeasure
        ? `${label} resumed at step ${join.child_offset}: baseline ${join.remeasure.identical ? 'bit-exact' : 'mismatch'}.`
        : `${label} resumed at step ${join.child_offset}.`;
      g.append(svg('g', {}, svg('title', { text }),
        svg('circle', { class: `join-badge${bad ? ' is-bad' : ''}`, cx: sx, cy: BAND / 2 + 0.5, r: 8 }),
        svg('path', { class: `join-glyph${bad ? ' is-bad' : ''}`,
          d: bad ? `M${sx - 2.6},${BAND / 2 - 2.1} l5.2,5.2 M${sx + 2.6},${BAND / 2 - 2.1} l-5.2,5.2`
            : `M${sx - 3.3},${BAND / 2 + 0.7} l2.3,2.4 l4.2,-5` })));
      if (!segments.some((seg) => seg.run.name === join.child) && sx + 14 + this.textWidth(label) <= this.width - 2) {
        g.append(svg('text', { class: 'run-label', x: sx + 14, y: BAND / 2 + 4.5, text: label }));
      }
    }
    return g;
  }

  lane(lane, pillText, pillMode) {
    const { x0, x1 } = this.bounds;
    const g = svg('g', {});
    const d = lane.scale;
    if (!d) {
      g.append(svg('text', { class: 'empty', x: (x0 + x1) / 2, y: (lane.top + lane.bottom) / 2 + 4, 'text-anchor': 'middle',
        text: 'Not measured' }));
      return g;
    }
    const inside = (v) => v >= d.lo && v <= d.hi && (!d.log || v > 0);
    for (const t of d.ticks) {
      if (!inside(t)) continue;
      const ty = d.y(t);
      g.append(svg('line', { class: 'grid', x1: x0, x2: x1, y1: ty, y2: ty }));
      g.append(svg('text', { x: x0 - 8, y: ty + 4, 'text-anchor': 'end', text: tickLabel(t) }));
    }

    const refs = this.references(lane);
    const goal = refs.find((r) => r.id === lane.zone);
    if (goal && (!d.log || goal.value > 0)) {
      const top = Math.max(lane.top, Math.min(lane.bottom, d.y(Math.min(goal.value, d.hi))));
      if (goal.value > d.lo && lane.bottom - top > 1) {
        g.append(svg('rect', { class: 'zone', x: x0, y: top, width: x1 - x0, height: lane.bottom - top }));
      }
    }

    const pills = refs.map((ref) => {
      const visible = inside(ref.value);
      const at = visible ? d.y(ref.value) : (ref.value > d.hi ? lane.top : lane.bottom);
      return { ref, visible, at, want: at, text: pillText(ref, pillMode), above: ref.value > d.hi };
    });
    spread(pills, lane.top + PILL_H / 2, lane.bottom - PILL_H / 2, PILL_H + PILL_GAP);
    for (const pill of pills) {
      const { ref } = pill;
      const tip = `${ref.label}: ${ref.value}${ref.measured_from ? ` (${ref.measured_from})` : ''}`;
      const group = svg('g', {}, svg('title', { text: tip }));
      if (pill.visible) {
        group.append(svg('line', { class: 'ref-line', x1: x0, x2: x1, y1: pill.at, y2: pill.at }));
        group.append(svg('path', { class: 'leader',
          d: `M${x1},${pill.at} L${x1 + 5},${pill.at} L${x1 + 10},${pill.y} L${x1 + PILL_LEAD},${pill.y}` }));
      }
      const arrow = pill.visible ? 0 : PILL_ARROW;
      const maxAvail = Math.max(24, this.width - 1 - (x1 + PILL_LEAD));
      const width = Math.max(24, Math.min(this.textWidth(pill.text) + PILL_PAD + arrow, maxAvail));
      const px = x1 + PILL_LEAD;
      group.append(svg('rect', { class: 'pill', x: px, y: pill.y - PILL_H / 2, width, height: PILL_H, rx: PILL_H / 2 }));
      if (!pill.visible) {
        const ax = px + 9;
        group.append(svg('path', { class: 'pill-arrow', d: pill.above
          ? `M${ax - 3.5},${pill.y + 2.5} L${ax + 3.5},${pill.y + 2.5} L${ax},${pill.y - 3} Z`
          : `M${ax - 3.5},${pill.y - 2.5} L${ax + 3.5},${pill.y - 2.5} L${ax},${pill.y + 3} Z` }));
      }
      group.append(svg('text', { class: 'pill-text', x: px + 9 + arrow, y: pill.y + 4, text: pill.text }));
      g.append(group);
    }

    // An unmatched step has a loss charge, not a new signed margin.
    // Extend the last measurement as an open guide, never as a measured sample.
    if (lane.key === 'sign') {
      let last = null;
      for (const step of this.steps) {
        if (isNumber(step.signed_error)) {
          last = inside(step.signed_error) ? { x: this.x(step.step), y: d.y(step.signed_error) } : null;
        } else if (step.corroborated === 0 && last && isNumber(step.carried_charge)) {
          const x = this.x(step.step);
          g.append(svg('line', { class: 'held-margin', x1: last.x, x2: x, y1: last.y, y2: last.y }));
          g.append(svg('rect', { class: 'held-margin', x: x - 4, y: last.y - 4, width: 8, height: 8 },
            svg('title', { text: `Step ${step.step}: last measured margin held · charge ${plain(step.carried_charge, 4)}` })));
          last.x = x;
        } else last = null;
      }
    }
    const dots = this.spacing >= 13;
    for (const series of lane.series) {
      let path = '';
      let run = [];
      const flush = () => {
        if (run.length === 1 || (dots && run.length)) {
          for (const [cx, cy] of run) {
            g.append(svg('circle', { class: `dot dot-${series.pen}`, cx, cy, r: 4 }));
          }
        }
        run = [];
      };
      for (const step of this.steps) {
        const v = step[series.key];
        if (!usable(v, d.log) || !inside(v)) { flush(); continue; }
        const cx = this.x(step.step);
        const cy = d.y(v);
        path += `${run.length ? 'L' : 'M'}${cx.toFixed(1)},${cy.toFixed(1)}`;
        run.push([cx, cy]);
      }
      if (path) g.append(svg('path', { class: `pen pen-${series.pen}`, d: path }));
      flush();
    }
    return g;
  }

  eventLane(lane) {
    const { x0, x1 } = this.bounds;
    const g = svg('g', {});
    const mid = (lane.top + lane.bottom) / 2;
    const rowA = (lane.top + mid) / 2;
    const rowB = (mid + lane.bottom) / 2;
    lane.rows = [rowA, rowB];
    g.append(svg('line', { class: 'ev-rule', x1: x0, x2: x1, y1: mid, y2: mid }));
    g.append(svg('text', { x: x0 - 8, y: rowA + 4, 'text-anchor': 'end', text: 'match' }));
    g.append(svg('text', { x: x0 - 8, y: rowB + 4, 'text-anchor': 'end', text: 'answer' }));
    const arm = Math.max(1.4, Math.min(3.6, this.spacing * 0.36));
    for (const step of this.steps) {
      const cx = this.x(step.step);
      if (step.corroborated === 1) {
        g.append(svg('circle', { class: 'ev-found', cx, cy: rowA, r: Math.min(3, arm + 0.3) }));
      } else if (step.corroborated === 0) {
        const w = Math.max(3, Math.min(this.spacing * 0.72, 12));
        g.append(svg('rect', { class: 'ev-lost', x: cx - w / 2, y: rowA - 5, width: w, height: 10, rx: 2 }));
      }
      const state = answerState(step.answer);
      if (state === 'exact') g.append(svg('circle', { class: 'ev-ring', cx, cy: rowB, r: arm + Math.min(2.6, arm) }));
      if (state === 'exact' || state === 'adds') {
        g.append(svg('path', { class: 'ev-plus', d: `M${cx - arm},${rowB} h${arm * 2} M${cx},${rowB - arm} v${arm * 2}` }));
      } else if (state === 'subtracts') {
        g.append(svg('path', { class: 'ev-minus', d: `M${cx - arm},${rowB} h${arm * 2}` }));
      } else {
        g.append(svg('circle', { class: 'ev-none', cx, cy: rowB, r: 1.6 }));
      }
    }
    return g;
  }

  axis(first, last) {
    const { x0 } = this.bounds;
    const g = svg('g', { 'aria-hidden': 'true' });
    const base = this.lanes.at(-1).bottom;
    const span = last - first;
    const room = this.spacing;
    const every = [1, 2, 5, 10, 20, 50, 100].find((n) => n * room >= 36) ?? 100;
    let lastX = -Infinity;
    for (let s = first; s <= last; s += 1) {
      const major = s % every === 0 || (span <= 4);
      if (!major && s !== last) continue;
      const tx = this.x(s);
      if (tx - lastX < 30) continue;
      g.append(svg('text', { x: tx, y: base + 20, 'text-anchor': 'middle', text: String(s) }));
      lastX = tx;
    }
    g.append(svg('text', { x: x0 - 8, y: base + 20, 'text-anchor': 'end', text: 'step' }));
    return g;
  }

  drawCursor() {
    if (!this.cursorLayer || !this.lanes) return;
    const layer = this.cursorLayer;
    layer.replaceChildren();
    const top = BAND + 4;
    const bottom = this.lanes.at(-1).bottom;
    const mark = (stepNumber, strong) => {
      const step = this.steps.find((s) => s.step === stepNumber);
      if (!step) return;
      const cx = this.x(stepNumber);
      layer.append(svg('line', { class: `cursor-line${strong ? '' : ' is-hover'}`, x1: cx, x2: cx, y1: top, y2: bottom }));
      if (strong) layer.append(svg('path', { class: 'cursor-cap', d: `M${cx - 5},${top - 1} h10 l-5,6 Z` }));
      for (const lane of this.lanes) {
        if (!lane.scale) continue;
        for (const series of lane.series) {
          const v = step[series.key];
          if (!usable(v, lane.scale.log) || v < lane.scale.lo || v > lane.scale.hi) continue;
          layer.append(svg('circle', { class: `cursor-dot dot-${series.pen}`, cx, cy: lane.scale.y(v), r: strong ? 4.8 : 4 }));
        }
      }
    };
    if (this.selected !== null) mark(this.selected, true);
    if (this.hovered !== null && this.hovered !== this.selected) mark(this.hovered, false);
  }

  showTip(stepNumber) {
    const step = stepNumber === null ? null : this.steps.find((s) => s.step === stepNumber);
    if (!step || !this.tipContent || !this.lanes) { this.tip.dataset.show = 'false'; return; }
    this.tip.replaceChildren(...this.tipContent(step));
    const cx = this.x(step.step);
    const width = this.tip.offsetWidth;
    const fitsRight = cx + 14 + width <= this.width - 4;
    const leftEdge = fitsRight ? cx + 14 : Math.max(4, cx - 14 - width);
    this.tip.style.transform = `translate(${Math.round(leftEdge)}px, ${BAND + BAND_GAP + 4}px)`;
    this.tip.dataset.show = 'true';
  }

  stepAt(event) {
    if (!this.steps.length || !this.invert || !this.lanes) return null;
    const rect = this.host.getBoundingClientRect();
    if (!rect.width) return null;
    const px = ((event.clientX - rect.left) / rect.width) * this.width;
    const raw = this.invert(px);
    let best = null;
    for (const s of this.steps) if (best === null || Math.abs(s.step - raw) < Math.abs(best - raw)) best = s.step;
    return best;
  }

  hover(step) {
    if (step === this.hovered) return;
    this.hovered = step;
    this.drawCursor();
    this.showTip(step);
  }

  select(step, fromUser = false) {
    if (step === null || step === undefined) return;
    this.selected = step;
    this.drawCursor();
    this.onSelect?.(step, fromUser);
  }

  key(event) {
    const list = this.steps.map((s) => s.step);
    if (!list.length) return;
    const index = Math.max(0, list.indexOf(this.selected));
    let next = null;
    if (event.key === 'ArrowLeft') next = list[Math.max(0, index - 1)];
    else if (event.key === 'ArrowRight') next = list[Math.min(list.length - 1, index + 1)];
    else if (event.key === 'Home') next = list[0];
    else if (event.key === 'End') next = list.at(-1);
    else if (event.key === 'Escape') { this.hovered = null; this.showTip(null); this.drawCursor(); return; }
    if (next === null) return;
    event.preventDefault();
    this.hovered = null;
    this.select(next, true);
    this.showTip(next);
  }
}

export function renderLegend(host, lineage) {
  if (!host || !lineage) return;
  const glyph = (...children) => svg('svg', { width: 18, height: 12, viewBox: '0 0 18 12', 'aria-hidden': 'true' }, ...children);
  const key = (pen) => el('span', { class: 'lm-key', 'data-pen': pen });
  const has = (name) => lineage.steps.some((s) => isNumber(s[name]));
  const refs = lineage.references || [];
  const startRef = refs.find((r) => r.id === 'start');
  const items = [];
  if (has('l_trace') || has('signed_error')) items.push([key('trace'), 'Measured trajectory']);
  if (has('signed_error') && lineage.steps.some(s => s.corroborated === 0 && isNumber(s.carried_charge))) {
    items.push([glyph(svg('line', { class: 'lg-ref', x1: 0, x2: 12, y1: 6, y2: 6 }),
      svg('rect', { class: 'lg-lost', x: 11, y: 3, width: 6, height: 6 })), 'Last margin held']);
  }
  if (has('combined_carried')) items.push([key('total'), 'Carried ledger']);
  if (refs.length) items.push([glyph(svg('line', { class: 'lg-ref', x1: 0, x2: 18, y1: 6, y2: 6 })), 'Baseline / reference']);
  if (startRef || refs.some((r) => r.id === 'sign-change')) {
    items.push([glyph(svg('rect', { class: 'lg-zone', x: 0, y: 1, width: 18, height: 10, rx: 2 })),
      `Below ${(startRef?.short || 'start').toLowerCase()}`]);
  }
  if (lineage.steps.some((s) => s.corroborated === 1 || s.corroborated === 0)) {
    items.push([glyph(svg('circle', { class: 'lg-found', cx: 9, cy: 6, r: 3 })), 'Matched']);
    items.push([glyph(svg('rect', { class: 'lg-lost', x: 4, y: 1, width: 10, height: 10, rx: 2 })), 'Unmatched (charged)']);
  }
  if (lineage.steps.some((s) => s.answer?.descent_op)) {
    items.push([glyph(svg('circle', { class: 'lg-ring', cx: 9, cy: 6, r: 5.4 }), svg('path', { class: 'lg-plus', d: 'M6,6 h6 M9,3 v6' })), 'Exact']);
    items.push([glyph(svg('path', { class: 'lg-plus', d: 'M6,6 h6 M9,3 v6' })), 'Adds descent']);
    items.push([glyph(svg('path', { class: 'lg-minus', d: 'M6,6 h6' })), 'Subtracts descent']);
  }
  host.replaceChildren(...items.map(([mark, text]) => el('li', {}, mark, text)));
}
