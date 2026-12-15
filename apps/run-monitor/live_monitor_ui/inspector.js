// Provenance, SHA-256 verification, dual-descent calibration cone, record checks, and step log.
// Preserves coneGeometry, admissibleSpan, and admissibleText free of top-level browser globals for Node ScriptTests.

import {
  value, count, clockCT, duration, shortHash, humanName, humanShortRun, full, descentText, plural, isNumber,
} from './format.js';

export const STEP_TABLE_COLUMNS = [
  ['Step', (s) => s.step, 'text'],
  ['Run · upd', (s, root) => `${humanShortRun(s.run, root)} · ${s.generation}`, 'text'],
  ['Measured (CT)', (s) => clockCT(s.measured_at) || '–', 'text'],
  ['Duration', (s) => duration(s.step_seconds) || '–', 'num'],
  ['L_trace', (s) => value(s.l_trace, 6), 'num', 'l_trace'],
  ['Outside', (s) => count(s.outside), 'num'],
  ['L_pre', (s) => value(s.l_pre, 5), 'num', 'l_pre'],
  ['s_pre', (s) => value(s.signed_error, 6), 'num', 'signed_error'],
  ['Match', (s) => (s.corroborated === 1 ? 'Matched' : s.corroborated === 0 ? 'Charged' : '–'), 'match'],
  ['Charge', (s) => value(s.carried_charge, 5), 'num', 'carried_charge'],
  ['Carried', (s) => value(s.combined_carried, 6), 'num', 'combined_carried'],
  ['Step len', (s) => value(s.applied_length, 5), 'num', 'applied_length'],
  ['Changed BF16', (s) => count(s.changed_values), 'num'],
  ['Written descent', (s) => {
    const a = s.answer || {};
    if (!a.available) return 'Archived';
    if (!a.descent_op) return 'Unread';
    return `${descentText(a)} · ${a.verdict ?? '?'}`;
  }, 'text'],
];

const STEP_TABLE_LIMIT = 14;

const LEDGER_RULES = {
  differentiated_is_anchor_plus_logged: 'differentiated = anchor + logged',
  carried_is_differentiated_plus_charge: 'carried = differentiated + charge',
  charge_only_when_a_cell_is_lost: 'charge iff unmatched',
  charge_equals_last_measured_loss: 'charge = last matched loss',
};

const BINDING_LABELS = {
  whole_build_review: 'Whole-build review',
  resume_checkpoint: 'Resume checkpoint',
  prior_carried_ledger: 'Carried ledger',
  calibration: 'Gradient calibration',
  policy: 'Pre-choice policy',
  reference: 'Reference trace',
  plan: 'Plan',
  research_context: 'Research context',
};

export function summarizeCheckItems(lineage) {
  if (!lineage) return { items: [], rows: [], ledger: { rows: [] } };
  const items = [];
  const ledger = lineage.checks || { rows: [] };
  const rows = ledger.rows || [];
  items.push({
    key: 'ledger',
    state: rows.length ? ledger.all_passed : null,
    short: rows.length ? `Carried ledger ${rows.length - (ledger.failing_steps?.length || 0)}/${rows.length}` : 'No carried ledger',
    what: rows.length
      ? `Carried-loss ledger verified on ${rows.length - (ledger.failing_steps?.length || 0)}/${rows.length} steps`
      : 'Single-objective trace lineage (no carried-loss ledger records)',
    detail: ledger.failing_steps?.length ? `Failing steps: ${ledger.failing_steps.join(', ')}` : 'All algebraic ledger identities hold',
  });
  for (const join of lineage.joins || []) {
    const label = humanShortRun(join.child, lineage.runs[0]?.name);
    items.push({
      key: `join-offset-${join.child}`,
      state: join.offsets_agree,
      short: `${label} offset step ${join.parent_last_step}`,
      what: `${label} resumes cleanly at step ${join.parent_last_step}`,
      detail: `Declared offset ${join.child_offset} via ${(join.via || 'checkpoint').replaceAll('_', ' ')}`,
    });
    if (join.remeasure) {
      items.push({
        key: `join-remeasure-${join.child}`,
        state: join.remeasure.identical,
        short: `${label} baseline ${join.remeasure.identical ? 'bit-exact' : 'mismatch'}`,
        what: `${label} step ${join.remeasure.step} baseline re-measurement`,
        detail: `L_trace ${full(join.remeasure.parent_l_trace)} → ${full(join.remeasure.child_l_trace)}; ` +
          `s_pre ${full(join.remeasure.parent_signed_error)} → ${full(join.remeasure.child_signed_error)}`,
      });
    }
  }
  for (const run of lineage.runs || []) {
    const label = humanShortRun(run.name, lineage.runs[0]?.name);
    const clean = run.malformed_lines === 0 && run.pending_partial_bytes === 0;
    items.push({
      key: `jsonl-${run.name}`,
      state: clean ? true : (run.malformed_lines ? false : null),
      short: `${label} · ${count(run.records)} records`,
      what: `${label} progress stream (${count(run.records)} JSONL records)`,
      detail: run.malformed_lines
        ? `${run.malformed_lines} malformed lines skipped`
        : run.pending_partial_bytes
          ? `${run.pending_partial_bytes} pending trailing bytes`
          : 'Zero malformed lines or partial writes',
    });
  }
  return { items, rows, ledger };
}

export function coneGeometry(c) {
  const theta = Math.acos(Math.max(-1, Math.min(1, c.cosine)));
  const combX = c.g_trace_norm + c.lambda_pre * c.g_pre_norm * Math.cos(theta);
  const combY = c.lambda_pre * c.g_pre_norm * Math.sin(theta);
  const phi = Math.atan2(combY, combX);
  const R = 130;
  const pt = (angle, r = R) => ({ x: r * Math.cos(angle), y: -r * Math.sin(angle) });
  const lo = theta - Math.PI / 2;
  const hi = Math.PI / 2;
  const boxes = [{ x0: -4, y0: -4, x1: 4, y1: 4 }];
  const textBox = (label, x, y, anchor) => {
    const w = label.length * 6.6;
    const x0 = anchor === 'end' ? x - w : anchor === 'middle' ? x - w / 2 : x;
    boxes.push({ x0, y0: y - 11, x1: x0 + w, y1: y + 4 });
    return { text: label, x, y, anchor };
  };
  const arm = (kind, angle, label, place) => {
    const tip = pt(angle);
    boxes.push({ x0: tip.x - 4, y0: tip.y - 4, x1: tip.x + 4, y1: tip.y + 4 });
    return { kind, tip, label: textBox(label, tip.x + place.dx, tip.y + place.dy, place.anchor) };
  };
  const out = pt(phi, R + 10);
  const arms = [
    arm('trace', 0, '−g_trace', { dx: 0, dy: 18, anchor: 'end' }),
    arm('pre', theta, '−g_pre', { dx: Math.cos(theta) < -0.35 ? -8 : 8, dy: -8, anchor: Math.cos(theta) < -0.35 ? 'end' : 'start' }),
  ];
  const stepTip = pt(phi);
  boxes.push({ x0: stepTip.x - 4, y0: stepTip.y - 4, x1: stepTip.x + 4, y1: stepTip.y + 4 });
  arms.push({ kind: 'step', tip: stepTip, label: textBox('step', out.x, out.y + 4, Math.cos(phi) < -0.35 ? 'end' : 'start') });
  for (let i = 0; i <= 24; i += 1) {
    const p = pt(lo + ((hi - lo) * i) / 24, R * 0.95);
    boxes.push({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
  }
  const away = (angle) => Math.min(...[0, theta, phi].map((other) => Math.abs(angle - other)));
  const spots = [lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75];
  const spot = away(spots[1]) > away(spots[0]) + 1e-9 ? spots[1] : spots[0];
  const at = pt(spot, R * 0.6);
  const wedgeLabel = textBox('dual descent', at.x, at.y + 4, 'middle');
  const a = pt(lo, R * 0.95);
  const b = pt(hi, R * 0.95);
  const pad = 6;
  const x0 = Math.min(...boxes.map((box) => box.x0)) - pad;
  const y0 = Math.min(...boxes.map((box) => box.y0)) - pad;
  const x1 = Math.max(...boxes.map((box) => box.x1)) + pad;
  const y1 = Math.max(...boxes.map((box) => box.y1)) + pad;
  const toDeg = (r) => (r * 180) / Math.PI;
  return {
    viewBox: [x0, y0, x1 - x0, y1 - y0], boxes, arms, wedgeLabel,
    wedge: `M0,0 L${a.x.toFixed(2)},${a.y.toFixed(2)} A${R * 0.95},${R * 0.95} 0 0 0 ${b.x.toFixed(2)},${b.y.toFixed(2)} Z`,
    angleTrace: toDeg(phi), anglePre: toDeg(theta - phi), theta: toDeg(theta),
  };
}

const positive = (v) => typeof v === 'number' && Number.isFinite(v) && v > 0;

export function admissibleSpan(c) {
  const hasLower = positive(c?.lambda_min);
  const hasUpper = positive(c?.lambda_max);
  const pick = positive(c?.lambda_pre) ? c.lambda_pre : null;
  const anchors = [hasLower ? c.lambda_min : null, hasUpper ? c.lambda_max : null, pick].filter((v) => v !== null);
  if (!anchors.length) return null;
  let lo = Math.floor(Math.log10(Math.min(...anchors)));
  let hi = Math.ceil(Math.log10(Math.max(...anchors)));
  if (!hasLower) lo -= 2;
  if (!hasUpper) hi += 2;
  if (hi <= lo) hi = lo + 1;
  if (hi - lo > 24) lo = hi - 24;
  return { lo, hi, hasLower, hasUpper, pick, from: hasLower ? c.lambda_min : null, to: hasUpper ? c.lambda_max : null };
}

export function admissibleText(c) {
  const low = positive(c?.lambda_min) ? value(c.lambda_min, 3) : '0';
  const high = positive(c?.lambda_max) ? value(c.lambda_max, 3) : '∞';
  return `${low} to ${high}`;
}

export function recordHref(path) {
  return `/api/record?path=${encodeURIComponent(path)}`;
}

// ---------- Torad React component builders (invoked only in browser) ----------

export function renderChecksSection(h, T, lineage) {
  const { items, rows } = summarizeCheckItems(lineage);
  const rules = [...new Set(rows.flatMap((r) => Object.keys(r.checks)))];

  const ruleBadges = rules.length
    ? h('div', { className: 'lm-status-line' },
      rules.map((rule) => {
        const tested = rows.filter((r) => rule in r.checks);
        const held = tested.filter((r) => r.checks[rule] === true).length;
        const ok = held === tested.length;
        return h(T.Badge, { key: rule, tone: ok ? 'live' : 'danger' },
          `${LEDGER_RULES[rule] || rule.replaceAll('_', ' ')} (${held}/${tested.length})`);
      }))
    : null;

  return h(T.Section, {
    kind: 'reference',
    asks: 'Do the carried-loss ledger and stitched continuation joins hold?',
    title: 'Record integrity checks',
  },
  ruleBadges,
  items.map((item) => {
    const tone = item.state === true ? 'live' : item.state === false ? 'danger' : 'info';
    const word = item.state === true ? 'Verified' : item.state === false ? 'Failed' : 'Recorded';
    return h(T.Row, {
      key: item.key,
      title: item.what,
      detail: item.detail,
      end: h(T.Status, { tone }, word),
    });
  }));
}

function buildConeVectorSvg(h, g) {
  const vb = g.viewBox.map((v) => v.toFixed(1)).join(' ');
  const labelNode = (lbl, key) => h('text', {
    key,
    x: lbl.x.toFixed(1),
    y: lbl.y.toFixed(1),
    textAnchor: lbl.anchor,
  }, lbl.text);

  return h('svg', {
    viewBox: vb,
    role: 'img',
    'aria-label': `Combined step sits ${g.angleTrace.toFixed(1)} degrees from minus g_trace and ${g.anglePre.toFixed(1)} degrees from minus g_pre`,
  },
  h('path', { className: 'cone-wedge', d: g.wedge }),
  labelNode(g.wedgeLabel, 'wedge-label'),
  g.arms.flatMap((arm) => [
    h('line', {
      key: `line-${arm.kind}`,
      className: `cone-arm is-${arm.kind}`,
      x1: 0,
      y1: 0,
      x2: arm.tip.x.toFixed(2),
      y2: arm.tip.y.toFixed(2),
    }),
    h('circle', {
      key: `tip-${arm.kind}`,
      className: `cone-tip is-${arm.kind}`,
      cx: arm.tip.x.toFixed(2),
      cy: arm.tip.y.toFixed(2),
      r: 3.6,
    }),
    labelNode(arm.label, `lbl-${arm.kind}`),
  ]));
}

function buildConeSpanSvg(h, c, span) {
  if (!span) return null;
  const W = 520;
  const H = 68;
  const { lo, hi } = span;
  const left = 26;
  const right = W - 26;
  const x = (v) => left + ((Math.log10(v) - lo) / (hi - lo)) * (right - left);
  const step = hi - lo > 8 ? 2 : 1;
  const ticks = [];
  for (let k = lo; k <= hi; k += step) {
    const px = x(10 ** k);
    ticks.push(
      h('line', { key: `t-${k}`, className: 'cone-axis', x1: px, x2: px, y1: 28, y2: 36 }),
      h('text', { key: `tl-${k}`, x: px, y: 54, textAnchor: 'middle' }, value(10 ** k, 1)),
    );
  }
  const from = span.hasLower ? x(span.from) : left;
  const to = span.hasUpper ? x(span.to) : right;

  return h('svg', {
    className: 'lm-cone-span-svg',
    viewBox: `0 0 ${W} ${H}`,
    role: 'img',
    'aria-label': `Admissible lambda from ${admissibleText(c)}; chosen ${value(c.lambda_pre, 4)}`,
  },
  h('line', { className: 'cone-axis', x1: left, x2: right, y1: 32, y2: 32 }),
  ticks,
  h('rect', { className: 'cone-range', x: from, y: 26, width: Math.max(1, to - from), height: 12, rx: 2 }),
  !span.hasLower && h('path', { className: 'cone-open', d: `M${left - 8},32 L${left},26 L${left},38 Z` }),
  !span.hasUpper && h('path', { className: 'cone-open', d: `M${right + 8},32 L${right},26 L${right},38 Z` }),
  span.pick !== null && h('line', { className: 'cone-pick', x1: x(span.pick), x2: x(span.pick), y1: 18, y2: 42 }),
  span.pick !== null && h('text', { x: x(span.pick), y: 13, textAnchor: 'middle' }, `λ_pre ${value(span.pick, 4)}`));
}

export function renderCalibrationSection(h, T, provenance) {
  const c = provenance?.calibration;
  if (!c || !c.available) {
    return h(T.Section, {
      kind: 'figure',
      asks: 'Are trace and pre-choice gradients inside a dual-descent cone?',
      title: 'Descent-weight calibration',
    },
    h(T.EmptyState, { title: 'No descent-weight calibration bound' },
      'This lineage declares no pre-choice gradient calibration artifact.'));
  }

  const drawable = [c.cosine, c.g_trace_norm, c.g_pre_norm, c.lambda_pre].every((v) => isNumber(v));
  const geom = drawable ? coneGeometry(c) : null;
  const span = admissibleSpan(c);
  const degrees = (v) => (isNumber(v) ? `${v.toFixed(2)}°` : '–');
  const bothFall = c.dot_trace_at_lambda_pre > 0 && c.dot_pre_at_lambda_pre > 0;
  const bounded = positive(c.lambda_max);

  const facts = [
    ['‖g_trace‖₂', value(c.g_trace_norm, 6)],
    ['‖g_pre‖₂', value(c.g_pre_norm, 6)],
    ['Gradient cosine / angle', `${value(c.cosine, 4)} (${degrees(geom?.theta)})`],
    ['Admissible λ span', admissibleText(c)],
    ['Chosen λ_pre', `${value(c.lambda_pre, 7)}${c.lambda_pre === c.lambda_balanced ? ' (bisector)' : ''}`],
    ['Step angles (trace / pre)', `${degrees(geom?.angleTrace)} / ${degrees(geom?.anglePre)}`],
    ['Measured tensors', `${count(c.eligible_tensors)} eligible (${count(c.prechoice_connected_tensors)} pre-choice)`],
    ['Measured at', clockCT(c.measured_at) || '–'],
  ];

  const b = c.binding;
  return h(T.Section, {
    kind: 'figure',
    asks: 'Are trace and pre-choice gradients inside a dual-descent cone?',
    title: 'Descent-weight calibration',
  },
  h('div', { className: 'lm-cone-layout' },
    h('figure', { className: 'lm-cone-bench', style: { margin: 0 } },
      geom && buildConeVectorSvg(h, geom),
      buildConeSpanSvg(h, c, span),
      h('figcaption', { className: 't-meta', style: { color: 'var(--bench-copy)' } },
        bounded
          ? 'Stock gradients > 90°: bounded dual-descent cone at balanced bisector λ_pre.'
          : 'Stock gradients ≤ 90°: open dual-descent cone at balanced bisector λ_pre.')),
    h('div', { className: 'lm-panel' },
      h('div', { className: 'lm-status-line' },
        h(T.Status, { tone: bothFall ? 'live' : 'danger' }, bothFall ? 'Dual descent verified' : 'Outside dual-descent cone'),
        h(T.Badge, { tone: c.admissible ? 'live' : 'waiting' }, c.admissible ? 'Admissible λ_pre' : 'Unverified λ_pre')),
      h('dl', { className: 'lm-dl' },
        facts.map(([k, val]) => h('div', { key: k },
          h('dt', { className: 't-body' }, k),
          h('dd', { className: 't-output' }, val)))),
      b?.record && h('div', { className: 'lm-status-line' },
        b.readable
          ? h(T.TextLink, { href: recordHref(b.record), external: true }, 'Open calibration record')
          : h('span', { className: 't-datum lm-faint' }, b.record),
        b.matches === true && h(T.Status, { tone: 'live' }, 'SHA-256 verified'),
        b.matches === false && h(T.Status, { tone: 'danger' }, `SHA-256 mismatch (${shortHash(b.on_disk_sha256)})`)))));
}

function buildShaManifestText(run) {
  const lines = [
    `run: ${run.name}`,
    `declaration: ${run.declaration?.path || 'missing'}`,
    `declaration_sha256: ${run.declaration?.sha256 || 'missing'}`,
  ];
  if (run.declaration?.git?.commit) {
    lines.push(`git_commit: ${run.declaration.git.commit}${run.declaration.git.modified_since_commit ? ' (dirty)' : ''}`);
  }
  if (run.original_model?.sha256) {
    lines.push(`original_model_sha256: ${run.original_model.sha256}`);
  }
  for (const [key, b] of Object.entries(run.bindings || {})) {
    if (!b) continue;
    const verdict = b.matches === true ? 'VERIFIED' : b.matches === false ? 'MISMATCH' : 'UNCHECKED';
    lines.push(`${key}: ${b.record}`);
    lines.push(`  declared_sha256: ${b.declared_sha256 || 'none'}`);
    lines.push(`  on_disk_sha256:  ${b.on_disk_sha256 || 'missing'} [${verdict}]`);
  }
  return lines.join('\n');
}

export function renderProvenanceSection(h, T, provenance, lineage) {
  if (!provenance) {
    return h(T.Section, {
      kind: 'reference',
      asks: 'Which declarations, commits and SHA-256 digests bind each run?',
      title: 'Provenance & bound SHA-256 records',
    },
    h(T.Status, { tone: 'info', working: true }, 'Loading run provenance and checking SHA-256 digests…'));
  }

  const repo = provenance.repository;
  const rootName = provenance.runs?.[0]?.name;

  return h(T.Section, {
    kind: 'reference',
    asks: 'Which declarations, commits and SHA-256 digests bind each run?',
    title: 'Provenance & bound SHA-256 records',
  },
  repo?.available && h('div', { className: 'lm-panel' },
    h('div', { className: 'lm-status-line' },
      h(T.Badge, { tone: 'info' }, `Branch: ${repo.branch || 'detached'}`),
      h('span', { className: 't-output' }, repo.commit?.slice(0, 12) || ''),
      h('span', { className: 't-body lm-muted' }, repo.subject || '')),
    h('span', { className: 't-datum lm-faint' }, `Runs directory: ${provenance.runs_dir}`)),

  (provenance.runs || []).map((run, idx) => {
    const f = run.fields || {};
    const range = lineage?.runs?.find((r) => r.name === run.name);
    const titleName = idx === 0 ? humanName(run.name) : humanShortRun(run.name, rootName);
    const spanBits = [
      range && range.first_step != null ? `steps ${range.first_step}–${range.last_step}` : null,
      f.declared_at ? clockCT(f.declared_at) : null,
    ].filter(Boolean).join(' · ');
    const summaryTitle = spanBits ? `${titleName} (${spanBits})` : titleName;

    const claims = [
      ['Hypothesis', f.hypothesis],
      ['Prediction', f.prediction],
      ['Falsifier', f.would_weaken_it],
      ['Observed result', run.result?.prediction_vs_result],
      ['Failures', run.result?.failures_only],
    ].filter(([, text]) => Boolean(text));

    const bindings = Object.entries(run.bindings || {}).filter(([, b]) => Boolean(b));
    const paramEntries = Object.entries(run.parameters || {});
    const rationale = [
      ['Why this direction', f.why_this_direction],
      ['Repeating pattern check', f.repeating_pattern_check],
      ['Stopping rule', typeof f.stopping === 'string' ? f.stopping : (f.stopping ? JSON.stringify(f.stopping) : null)],
    ].filter(([, text]) => Boolean(text));

    return h(T.Disclosure, { key: run.name, title: summaryTitle },
      h('div', { className: 'lm-prov-body' },
        h('div', { className: 'lm-toolbar-links' },
          run.declaration?.path && h(T.TextLink, { href: recordHref(run.declaration.path), external: true }, 'Declaration JSON'),
          run.bindings?.whole_build_review?.readable && h(T.TextLink, {
            href: recordHref(run.bindings.whole_build_review.record),
            external: true,
          }, 'Whole-build review'),
          run.mlflow?.url && h(T.TextLink, { href: run.mlflow.url, external: true }, 'MLflow run')),

        claims.length > 0 && h('div', { className: 'lm-claims-grid' },
          claims.map(([heading, text]) => h('div', { key: heading, className: 'lm-claim' },
            h('strong', { className: 't-title' }, heading),
            h('p', { className: 't-body lm-muted' }, text)))),

        bindings.length > 0 && h('div', { className: 'lm-stack' },
          bindings.map(([key, b]) => {
            const label = BINDING_LABELS[key] || key.replaceAll('_', ' ');
            const ok = b.matches === true;
            const bad = b.matches === false;
            return h(T.Row, {
              key,
              title: label,
              detail: `${b.record} · SHA-256 ${shortHash(b.declared_sha256)}`,
              end: h('span', { className: 'lm-status-line' },
                b.readable && h(T.TextLink, { href: recordHref(b.record), external: true }, 'Inspect'),
                h(T.Status, { tone: ok ? 'live' : bad ? 'danger' : 'waiting' },
                  ok ? 'SHA-256 verified' : bad ? 'Digest mismatch' : (b.on_disk_sha256 ? 'Unhashed' : 'Archived'))),
            });
          })),

        (rationale.length > 0 || paramEntries.length > 0) && h(T.Disclosure, {
          title: `Method rationale & derived parameters (${rationale.length + paramEntries.length})`,
        },
        h('div', { className: 'lm-prov-body' },
          rationale.map(([heading, text]) => h('div', { key: heading, className: 'lm-claim' },
            h('strong', { className: 't-title' }, heading),
            h('p', { className: 't-body lm-muted' }, text))),
          paramEntries.length > 0 && h('dl', { className: 'lm-dl' },
            paramEntries.map(([name, p]) => h('div', { key: name },
              h('dt', { className: 't-title' }, name.replaceAll('_', ' ')),
              h('dd', { className: 't-body lm-muted' },
                h('span', { className: 't-output' }, String(p.value ?? '–')),
                p.measured_from ? ` · from ${p.measured_from}` : '',
                p.derivation ? ` · ${p.derivation}` : '')))))),

        h(T.Code, { label: `SHA-256 verification manifest · ${run.name}` }, buildShaManifestText(run))));
  }),

  lineage?.references?.length > 0 && h(T.Disclosure, {
    title: `Bound chart reference lines (${lineage.references.length})`,
  },
  h('dl', { className: 'lm-dl' },
    lineage.references.map((ref) => h('div', { key: `${ref.metric}-${ref.id}` },
      h('dt', { className: 't-title' }, ref.label),
      h('dd', { className: 't-body lm-muted' },
        h('span', { className: 't-output' }, full(ref.value)),
        ` · ${ref.measured_from || ''}`,
        ref.derivation ? ` (${ref.derivation})` : ''))))));
}

export function renderStepLogSection(h, T, {
  lineage, selectedStep, onSelectStep, expanded, onToggleExpanded,
}) {
  if (!lineage) return null;
  const allSteps = lineage.steps || [];
  const root = lineage.runs?.[0]?.name;
  const exportJsonHref = `/api/lineages/${encodeURIComponent(lineage.id)}/export.json`;
  const exportCsvHref = `/api/lineages/${encodeURIComponent(lineage.id)}/export.csv`;

  let visibleSteps = allSteps;
  let hiddenCount = 0;
  if (!expanded && allSteps.length > STEP_TABLE_LIMIT + 2) {
    const tailStart = allSteps.length - STEP_TABLE_LIMIT;
    const keep = new Set([0, ...Array.from({ length: STEP_TABLE_LIMIT }, (_, i) => tailStart + i)]);
    const selIdx = allSteps.findIndex((s) => s.step === selectedStep);
    if (selIdx >= 0) keep.add(selIdx);
    visibleSteps = allSteps.filter((_, idx) => keep.has(idx));
    hiddenCount = allSteps.length - visibleSteps.length;
  }

  const rows = [];
  let prevRun = null;
  let prevStepNum = null;

  for (const step of visibleSteps) {
    if (prevStepNum !== null && step.step - prevStepNum > 1) {
      const gapCount = allSteps.filter((s) => s.step > prevStepNum && s.step < step.step).length;
      if (gapCount > 0) {
        rows.push(h('tr', { key: `gap-${prevStepNum}-${step.step}` },
          h('td', { colSpan: STEP_TABLE_COLUMNS.length, className: 't-meta lm-faint' },
            `${plural(gapCount, 'intermediate step')} omitted — expand table to inspect all ${allSteps.length} steps.`)));
      }
    }
    const isSelected = step.step === selectedStep;
    const isSplice = Boolean(prevRun && step.run !== prevRun);
    prevRun = step.run;
    prevStepNum = step.step;

    rows.push(h('tr', {
      key: `step-${step.step}`,
      className: isSplice ? 'lm-splice-row' : undefined,
      'aria-selected': isSelected,
      'data-clickable': 'true',
      tabIndex: 0,
      onClick: () => onSelectStep(step.step, true),
      onKeyDown: (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onSelectStep(step.step, true);
        }
      },
    },
    STEP_TABLE_COLUMNS.map(([colTitle, getter, kind, rawKey], colIdx) => {
      const cellVal = String(getter(step, root));
      const Tag = colIdx === 0 ? 'th' : 'td';
      const titleAttr = rawKey ? full(step[rawKey]) : undefined;
      if (kind === 'match') {
        const content = step.corroborated === 1
          ? h(T.Status, { tone: 'live' }, 'Matched')
          : step.corroborated === 0
            ? h(T.Status, { tone: 'waiting' }, 'Charged')
            : '–';
        return h(Tag, { key: colTitle, className: 't-body' }, content);
      }
      return h(Tag, {
        key: colTitle,
        scope: colIdx === 0 ? 'row' : undefined,
        className: kind === 'num' ? 't-code' : 't-body',
        title: titleAttr,
      }, cellVal);
    })));
  }

  return h(T.Section, {
    kind: 'figure',
    asks: 'What was measured at each update?',
    title: 'Step log & full-precision exports',
  },
  h('div', { className: 'lm-controls-top' },
    h('span', { className: 't-meta lm-muted' },
      `Select any step row to synchronize the trajectory cursor and readout (${plural(allSteps.length, 'measured step')}).`),
    h('div', { className: 'lm-toolbar-links' },
      h(T.TextLink, { href: exportJsonHref }, 'Export lineage JSON'),
      h(T.TextLink, { href: exportCsvHref }, 'Export step CSV'),
      allSteps.length > STEP_TABLE_LIMIT + 2 && h(T.Button, {
        tone: 'outline',
        onClick: onToggleExpanded,
      }, expanded ? `Show recent ${STEP_TABLE_LIMIT} steps` : `Show all ${allSteps.length} steps (+${hiddenCount})`))),
  h('div', { className: 'lm-table-wrap', role: 'region', 'aria-label': 'Measured step log' },
    h('table', { className: 'lm-table' },
      h('thead', null,
        h('tr', null, STEP_TABLE_COLUMNS.map(([colTitle]) => h('th', { key: colTitle, scope: 'col', className: 't-title' }, colTitle)))),
      h('tbody', null, rows))));
}
