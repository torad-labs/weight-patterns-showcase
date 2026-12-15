// Checkpoint & written Joule energy-chain comparison models for Torad.Compare + Torad.Disclosure + Torad.Code.
// Preserves compareRows (and rowsFor / correctRows) free of top-level browser globals for Node ScriptTests.

import { plain, value, count, humanName, isNumber } from './format.js';

const MINUS = '−';

function op(sign) { return sign === '-' ? MINUS : sign; }

function equation(eq) {
  if (!eq) return null;
  return `${eq.left} ${op(eq.op ?? '?')} ${eq.right} = ${eq.result} J`;
}

function joules(v) { return v === null || v === undefined ? null : `${v} J`; }

export function rowsFor(reading) {
  const r = reading || {};
  return {
    start: { text: joules(r.initial_ke_j), energy: r.initial_ke_j },
    descent: { text: equation(r.descent), energy: r.descent?.result },
    friction: { text: equation(r.after_friction), energy: r.after_friction?.result },
    available: { text: joules(r.available_j), energy: r.available_j },
    required: { text: joules(r.required_j), energy: r.required_j },
    verdict: { text: r.verdict ?? null },
  };
}

export function correctRows(reading) {
  const c = reading?.correct;
  if (!c) return null;
  return {
    start: { text: joules(reading.initial_ke_j), energy: reading.initial_ke_j },
    descent: { text: equation(c.descent), energy: c.descent?.result },
    friction: { text: equation(c.after_friction), energy: c.after_friction?.result },
    available: { text: joules(c.after_friction?.result), energy: c.after_friction?.result },
    required: { text: joules(reading.required_j), energy: reading.required_j },
    verdict: { text: c.verdict ?? null },
  };
}

const ROWS = [
  ['start', 'Initial KE'],
  ['descent', 'After descent'],
  ['friction', 'After friction'],
  ['available', 'Available'],
  ['required', 'Required'],
  ['verdict', 'Verdict'],
];

export function compareRows(rows, truth) {
  const states = {};
  let agree = 0;
  let expected = 0;
  for (const [key] of ROWS) {
    const want = truth?.[key]?.text;
    const got = rows?.[key]?.text;
    const stated = got !== null && got !== undefined;
    if (want === null || want === undefined) { states[key] = null; continue; }
    expected += 1;
    if (stated && got === want) { agree += 1; states[key] = 'ok'; } else states[key] = stated ? 'bad' : 'missing';
  }
  return { states, agree, expected, all: expected > 0 && agree === expected, descentOk: states.descent === 'ok' };
}

export function buildStepCompareModel(lineage, selectedStepNumber) {
  const steps = lineage?.steps || [];
  if (!steps.length) return null;

  const first = steps[0];
  const latest = steps.at(-1);
  const traced = steps.filter((s) => isNumber(s.l_trace));
  const best = traced.reduce((a, b) => (a === null || b.l_trace < a.l_trace ? b : a), null);
  const selected = steps.find((s) => s.step === selectedStepNumber) || latest;
  const startRef = (lineage.references || []).find((r) => r.id === 'start');
  const startWord = startRef?.short || 'Start';

  const candidates = [];
  const seen = new Set();
  const push = (stepObj, prefix) => {
    if (!stepObj || seen.has(stepObj.step)) return;
    seen.add(stepObj.step);
    candidates.push({ stepObj, label: `${prefix} · step ${stepObj.step}` });
  };
  push(first, startWord);
  if (best && best.step !== first.step) push(best, 'Lowest loss');
  if (selected && !seen.has(selected.step)) push(selected, selected.step === latest?.step ? 'Latest' : 'Selected');
  if (latest && !seen.has(latest.step)) push(latest, 'Latest');

  const columns = candidates.map((c) => c.label);
  const stepByColumn = Object.fromEntries(candidates.map((c) => [c.label, c.stepObj.step]));
  const activeEntry = candidates.find((c) => c.stepObj.step === selected?.step) || candidates.at(-1);

  const maxTrace = Math.max(1e-12, ...steps.map((s) => (isNumber(s.l_trace) ? s.l_trace : 0)));
  const maxCarried = Math.max(1e-12, ...steps.map((s) => (isNumber(s.combined_carried) ? s.combined_carried : 0)));
  const maxAbsSign = Math.max(0, ...steps.map(s => Math.abs(s.signed_error || 0)));
  const shares = key => {
    const values = candidates.map(({ stepObj }) => stepObj[key] || 0);
    const peak = Math.max(...values);
    return values.map(v => peak ? v / peak : 0);
  };
  const firstSigned = steps.find((s) => isNumber(s.signed_error))?.signed_error;

  const rows = [
    {
      label: 'Whole-trace loss',
      values: candidates.map(({ stepObj }) => plain(stepObj.l_trace, 4)),
      fractions: candidates.map(({ stepObj }) => (isNumber(stepObj.l_trace) ? stepObj.l_trace / maxTrace : 0)),
      tones: candidates.map(({ stepObj }) => {
        if (!isNumber(stepObj.l_trace) || !isNumber(first.l_trace) || stepObj.step === first.step) return undefined;
        if (stepObj.l_trace > first.l_trace * 1.02) return 'danger';
        if (stepObj.corroborated === 0 || (best && stepObj.step !== best.step && stepObj.l_trace > best.l_trace * 1.15)) return 'waiting';
        if (stepObj.l_trace < first.l_trace * 0.995) return 'live';
        return 'info';
      }),
    },
  ];

  if (steps.some((s) => isNumber(s.signed_error) || s.corroborated !== null)) {
    rows.push({
      label: 'Pre-choice margin',
      values: candidates.map(({ stepObj }) => (
        isNumber(stepObj.signed_error)
          ? plain(stepObj.signed_error, 4)
          : stepObj.corroborated === 0 ? `Unmatched` : '–'
      )),
      fractions: candidates.map(({ stepObj }) => (
        isNumber(stepObj.signed_error)
          ? Math.abs(stepObj.signed_error) / (maxAbsSign || 1)
          : 0 // A carried loss is not a signed margin.
      )),
      tones: candidates.map(({ stepObj }) => {
        if (stepObj.corroborated === 0) return 'waiting';
        if (!isNumber(stepObj.signed_error) || !isNumber(firstSigned) || stepObj.step === first.step) return undefined;
        return Math.abs(stepObj.signed_error) < Math.abs(firstSigned) ? 'live' : 'waiting';
      }),
    });
  }

  if (steps.some((s) => isNumber(s.combined_carried))) {
    rows.push({
      label: 'Carried ledger total',
      values: candidates.map(({ stepObj }) => plain(stepObj.combined_carried, 4)),
      fractions: candidates.map(({ stepObj }) => (
        isNumber(stepObj.combined_carried) ? stepObj.combined_carried / maxCarried : 0
      )),
    });
  }

  if (steps.some((s) => s.outside !== null && s.outside !== undefined)) {
    rows.push({
      label: 'Outside tolerance',
      fractions: shares('outside'),
      values: candidates.map(({ stepObj }) => (stepObj.outside != null ? `${count(stepObj.outside)} cells` : '–')),
    });
  }

  rows.push({
    label: 'Step length (η·‖Δ‖)',
    fractions: shares('applied_length'),
    values: candidates.map(({ stepObj }) => (
      isNumber(stepObj.applied_length) ? value(stepObj.applied_length, 4) : (stepObj.step === first.step ? '0 (baseline)' : '–')
    )),
  });

  rows.push({
    label: 'Changed BF16 weights',
    fractions: shares('changed_values'),
    values: candidates.map(({ stepObj }) => (
      stepObj.changed_values != null ? `${count(stepObj.changed_values)} values` : (stepObj.step === first.step ? '0 values' : '–')
    )),
  });

  return {
    columns,
    rows,
    value: activeEntry?.label || columns[0],
    stepByColumn,
  };
}

export function buildEnergyCompareModel({ base, best, current, baseStep, bestStep, currentStep, startName = 'Start' }) {
  const baseRows = base?.available ? rowsFor(base.reading) : null;
  const bestRows = best?.available ? rowsFor(best.reading) : null;
  const curRows = current?.available ? rowsFor(current.reading) : null;
  const truth = correctRows(base?.reading) || correctRows(best?.reading) || correctRows(current?.reading);
  if (!baseRows && !bestRows && !curRows && !truth) return null;

  const cols = [];
  const seenSteps = new Set();
  const addStepCol = (stepNum, prefix, rowSet, record) => {
    if (stepNum === null || stepNum === undefined || seenSteps.has(stepNum)) return;
    seenSteps.add(stepNum);
    cols.push({
      label: `${prefix} · step ${stepNum}`,
      step: stepNum,
      rows: rowSet,
      record,
      kind: 'step',
    });
  };

  addStepCol(baseStep, startName, baseRows, base);
  if (bestStep !== null && bestStep !== undefined && bestStep !== baseStep) {
    addStepCol(bestStep, 'Lowest loss', bestRows, best);
  }
  if (currentStep !== null && currentStep !== undefined && !seenSteps.has(currentStep)) {
    addStepCol(currentStep, 'Selected', curRows, current);
  }
  if (truth) {
    cols.push({
      label: 'Expected physics',
      step: null,
      rows: truth,
      record: null,
      kind: 'truth',
    });
  }

  const energies = cols.map((c) => c.rows).filter(Boolean)
    .flatMap((r) => Object.values(r).map((cell) => cell.energy))
    .filter((v) => isNumber(v) && v > 0);
  const scale = energies.length ? Math.max(...energies) : 1;

  const verdicts = cols.map((c) => (c.kind !== 'truth' && truth && c.rows ? compareRows(c.rows, truth) : null));

  const rows = ROWS.map(([key, rowLabel]) => {
    const hasEnergy = key !== 'verdict';
    return {
      label: hasEnergy ? `${rowLabel} (J)` : 'Conservation verdict',
      values: cols.map((c) => {
        if (!c.rows) return 'Not on disk';
        return c.rows[key]?.text ?? 'Unstated';
      }),
      fractions: hasEnergy
        ? cols.map((c) => {
          const e = c.rows?.[key]?.energy;
          return isNumber(e) && scale > 0 ? Math.max(0, e / scale) : 0;
        })
        : undefined,
      tones: cols.map((c, idx) => {
        if (c.kind === 'truth') return 'info';
        if (!c.rows) return 'waiting';
        const v = verdicts[idx];
        const st = v?.states?.[key];
        if (st === 'ok') return 'live';
        if (st === 'bad') return 'danger';
        if (st === 'missing') return 'waiting';
        return undefined;
      }),
    };
  });

  const activeCol = cols.find((c) => c.step === currentStep) || cols[0];
  const stepByColumn = Object.fromEntries(cols.filter((c) => c.step !== null).map((c) => [c.label, c.step]));

  return {
    columns: cols.map((c) => c.label),
    rows,
    value: activeCol?.label || cols[0].label,
    stepByColumn,
  };
}

export function buildAnswerDisclosures({ base, best, current, baseStep, bestStep, currentStep }) {
  const entries = [];
  const seen = new Set();
  const push = (record, stepNum, roleLabel) => {
    if (stepNum === null || stepNum === undefined || seen.has(stepNum)) return;
    seen.add(stepNum);
    const tokBit = record?.tokens ? ` · ${record.tokens} tokens` : '';
    const srcBit = record?.source ? `loop/${record.generation}/${record.source}` : 'archived capture';
    const runBit = record?.run ? `${humanName(record.run)} · ` : '';
    entries.push({
      id: `step-${stepNum}`,
      title: `${roleLabel} (step ${stepNum}) written capture${tokBit}`,
      codeLabel: `${runBit}${srcBit}`,
      content: record?.available ? record.content : (record?.note || 'Answer text not on this disk (archived).'),
    });
  };
  push(base, baseStep, 'Start');
  if (bestStep !== null && bestStep !== undefined && bestStep !== baseStep && bestStep !== currentStep) {
    push(best, bestStep, 'Lowest loss');
  }
  if (currentStep !== baseStep) {
    push(current, currentStep, 'Selected');
  }
  return entries;
}
