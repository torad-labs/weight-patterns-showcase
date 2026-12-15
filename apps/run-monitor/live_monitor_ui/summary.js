// Pure status, readout, queue classification, and host telemetry builders for Torad components.
// Preserves statusText, derive, and signReading with exact signatures for Node ScriptTests.

import {
  plain, against, percent, clockCT, ago, duration, bytes, count,
  humanName, humanShortRun, plural, isNumber, answerState,
} from './format.js';

// Exclude "All" — Torad.Worklist prepends "All" automatically (Worklist/README.md).
export const WORKLIST_FILTERS = ['Running', 'Failed', 'Stopped', 'Complete', 'Archived'];

export function verdictToneFor(tone) {
  if (tone === 'good') return 'live';
  if (tone === 'watch') return 'waiting';
  if (tone === 'caution') return 'danger';
  return 'info';
}

export function verdictWordFor(tone) {
  if (tone === 'good') return 'Improving';
  if (tone === 'watch') return 'Mixed';
  if (tone === 'caution') return 'Regressing';
  return 'Steady';
}

export function statusToneFor(status) {
  const state = status?.state;
  if (state === 'running') return 'live';
  if (state === 'stopping') return 'waiting';
  if (state === 'failed') return 'danger';
  if (state === 'stopped') {
    const code = status?.exit?.exit_code;
    return isNumber(code) && code !== 0 ? 'danger' : 'info';
  }
  return 'waiting';
}

export function statusText(s, n) {
  const measured = n !== undefined && n !== null;
  const exitAt = clockCT(s.exit?.at || s.last_record_at);
  const exited = exitAt ? `Exited ${exitAt}. ` : '';
  if (s.state === 'running') {
    return { headline: measured ? `Running, step ${n + 1} in progress` : 'Running, taking its first measurement',
      sub: s.activity ? `${s.activity}.` : 'Active.' };
  }
  if (s.state === 'stopping') {
    return { headline: measured ? `Stopping after step ${n}` : 'Stopping before the first step was measured',
      sub: 'Finishing current transition and saving checkpoint.' };
  }
  if (s.state === 'stopped') {
    return { headline: measured ? `Stopped after step ${n}` : 'Stopped before the first step was measured',
      sub: `${exited}${s.checkpoint_saved ? 'Checkpoint saved.' : 'Clean exit.'}` };
  }
  if (s.state === 'failed') {
    return { headline: measured ? `Failed after step ${n}` : 'Failed before the first step was measured',
      sub: `${exited}${s.checkpoint_saved ? 'Checkpoint saved before exit.' : 'No exit checkpoint recorded.'}` };
  }
  const since = clockCT(s.last_record_at);
  return { headline: 'No recent records',
    sub: `${since ? `Nothing since ${since}: no` : 'No'} active unit, exit record, or new step.` };
}

export function derive(lineage) {
  const steps = lineage.steps;
  const refs = Object.fromEntries((lineage.references || []).map((r) => [r.id, r]));
  const latest = steps.at(-1) ?? null;
  const traced = steps.filter((s) => isNumber(s.l_trace));
  const start = refs.start ?? (traced[0] ? { value: traced[0].l_trace, short: 'Start' } : null);
  const best = traced.reduce((a, b) => (a === null || b.l_trace < a.l_trace ? b : a), null);
  const signed = steps.filter((s) => isNumber(s.signed_error));
  const signStart = signed[0] ?? null;
  const signNow = signed.at(-1) ?? null;
  const signBest = signed.reduce((a, b) => (a === null || Math.abs(b.signed_error) < Math.abs(a.signed_error) ? b : a), null);
  const states = steps.map((s) => answerState(s.answer));
  return { steps, refs, latest, traced, start, best, signed, signStart, signNow, signBest, states };
}

export function signReading(d) {
  const { signStart, signNow, signBest, latest, refs } = d;
  if (!signNow || !signStart) return null;
  const start = signStart.signed_error;
  const now = signNow.signed_error;
  const from = Math.abs(start);
  const crossed = start !== 0 && now !== 0 && Math.sign(now) !== Math.sign(start);
  const progress = from > 0 ? (from - Math.abs(now)) / from : 0;
  const flip = refs?.['sign-change'];
  const flipOnBar = Boolean(flip) && isNumber(flip.value) && start * flip.value > 0 && Math.abs(flip.value) < from;
  const flipAt = flipOnBar ? (from - Math.abs(flip.value)) / from : null;
  let tone = null;
  let moved = 'unchanged';
  if (crossed) {
    tone = 'watch';
    moved = `crossed 0 (${plain(Math.abs(now), 3)} past)`;
  } else if (Math.abs(progress) >= 0.0005) {
    tone = progress > 0 ? 'good' : 'watch';
    moved = `${percent(Math.abs(progress))} ${progress > 0 ? 'toward 0' : 'further from 0'}`;
  }
  return {
    start, now, from, crossed, progress, tone, moved,
    text: plain(now, 4),
    startText: plain(start, 3),
    fill: crossed ? 1 : Math.max(0, Math.min(1, progress)),
    flipAt,
    flipText: flipOnBar ? plain(flip.value, 3) : null,
    flipLabel: flipAt !== null && flipAt > 0.24 && flipAt < 0.72,
    stale: signNow.step !== latest.step,
    step: signNow.step,
    best: signBest && signBest.step !== signNow.step ? { text: plain(signBest.signed_error, 4), step: signBest.step } : null,
  };
}

export function classifyWorklistItem(summaryItem, hydrated, isSelectedInMonitor = false) {
  const detailBits = [
    summaryItem.member ? humanName(summaryItem.member) : null,
    `Step ${summaryItem.latest_step ?? '–'}`,
    plural(summaryItem.runs?.length || 1, 'run'),
    summaryItem.last_record_at ? clockCT(summaryItem.last_record_at) : null,
  ].filter(Boolean).join(' · ');

  let status = 'Archived';
  let tone = 'info';
  let working = false;
  let description = `Slug: ${summaryItem.id} · ${plural(summaryItem.runs?.length || 1, 'stitched run')}.`;

  if (hydrated?.status) {
    const st = hydrated.status;
    const leafResult = hydrated.runs?.at(-1)?.result;
    const hasResult = Boolean(leafResult && (leafResult.prediction_vs_result || leafResult.completed_updates !== null));
    const badExit = st.exit && isNumber(st.exit.exit_code) && st.exit.exit_code !== 0;

    if (st.state === 'running' || st.state === 'stopping') {
      status = 'Running';
      tone = st.state === 'stopping' ? 'waiting' : 'live';
      working = true;
    } else if (st.state === 'failed') {
      status = 'Failed';
      tone = 'danger';
    } else if (st.state === 'stopped') {
      if (badExit) {
        status = 'Stopped';
        tone = 'danger';
      } else if (hasResult) {
        status = 'Complete';
        tone = 'info';
      } else {
        status = 'Stopped';
        tone = 'waiting';
      }
    } else if (hasResult) {
      status = 'Complete';
      tone = 'info';
    } else {
      status = 'Archived';
      tone = 'waiting';
    }

    const stWords = statusText(st, hydrated.steps?.at(-1)?.step);
    const verdictHeadline = hydrated.verdict?.headline ? `${hydrated.verdict.headline}. ` : '';
    description = `${verdictHeadline}${stWords.headline} (${stWords.sub}) · ID: ${summaryItem.id}`;
  }

  return {
    id: summaryItem.id,
    title: humanName(summaryItem.id),
    detail: detailBits,
    status,
    tone,
    working,
    description,
    action: isSelectedInMonitor ? 'Open in monitor' : 'Inspect lineage',
  };
}

export function buildRunProgressModel(lineage) {
  if (!lineage?.status) return null;
  const st = lineage.status;
  if (st.state !== 'running' && st.state !== 'stopping') return null;
  const winSteps = lineage.evaluation_window?.steps;
  if (!isNumber(winSteps) || winSteps <= 0) return null;

  const activeRun = st.run;
  const activeSteps = lineage.steps.filter((s) => s.run === activeRun);
  // Exclude step 0 baseline when counting completed updates in the active window.
  const updatesCompleted = Math.max(0, activeSteps.length - 1);
  const completedInWindow = updatesCompleted % winSteps;
  const fraction = Math.max(0, Math.min(1, completedInWindow / winSteps));

  const phase = st.last_phase;
  const stageIndex = phase === 'native_weights_installed' ? 1
    : phase === 'fresh_measurement_complete' ? 2
      : phase === 'exit_checkpoint_saved' ? 3 : 0;
  const stageNames = ['Compute proposal', 'Install BF16 weights', 'Measure fresh trace', 'Archive & checkpoint'];
  const steps = stageNames.map((name, idx) => ({
    name,
    state: idx < stageIndex ? 'done' : idx === stageIndex ? 'active' : 'next',
  }));

  return {
    label: `Evaluation window (${completedInWindow} of ${winSteps} updates)`,
    value: fraction,
    phase: st.state === 'stopping' ? 'paused' : 'running',
    status: st.activity || 'Active',
    steps,
  };
}

export function buildLineageReadouts(lineage, selectedStep) {
  if (!lineage) return [];
  const d = derive(lineage);
  const focus = selectedStep || d.latest;
  const out = [];
  const maxTrace = Math.max(1e-9, ...d.steps.map((s) => (isNumber(s.l_trace) ? s.l_trace : 0)), d.start?.value || 0);

  if (focus && isNumber(focus.l_trace)) {
    const startName = (d.start?.short || 'start').toLowerCase();
    const rel = d.start && focus.step !== d.steps[0]?.step ? against(focus.l_trace, d.start.value) : null;
    const relBit = rel ? `${rel.text} ${rel.side} ${startName}` : `Baseline at step ${focus.step}`;
    const bestBit = d.best ? ` · best ${plain(d.best.l_trace, 3)} at ${d.best.step}` : '';
    const regressed = d.best && focus.step !== d.best.step && focus.l_trace > d.best.l_trace * 1.15;
    out.push({
      key: 'l_trace',
      kind: 'meter',
      heading: 'Whole-trace loss',
      value: plain(focus.l_trace, 3),
      meterValue: Number(focus.l_trace.toPrecision(3)),
      meterMax: Number(maxTrace.toPrecision(3)),
      tone: regressed ? 'waiting' : (d.start && focus.l_trace < d.start.value * 0.995 ? 'live' : 'info'),
      label: 'Loss vs peak',
      context: `${relBit}${bestBit}`,
    });
  }

  const signR = signReading(d);
  if (focus && (isNumber(focus.signed_error) || focus.corroborated === 0 || signR)) {
    const isCarried = !isNumber(focus.signed_error) && focus.corroborated === 0;
    const numVal = isNumber(focus.signed_error)
      ? Math.abs(focus.signed_error)
      : (isCarried && isNumber(focus.carried_charge) ? focus.carried_charge : 0);
    const maxSign = Math.max(...d.steps.map(s => isCarried
      ? s.carried_charge || 0 : Math.abs(s.signed_error || 0)));
    const valText = isNumber(focus.signed_error)
      ? plain(focus.signed_error, 4)
      : isCarried ? plain(focus.carried_charge, 3) : (signR?.text ?? '–');
    const ctx = isCarried
      ? `Step ${focus.step} · margin unmatched`
      : signR
        ? `${signR.moved} · start ${signR.startText} → target 0`
        : 'Target projection 0';
    out.push({
      key: 's_pre',
      kind: 'meter',
      value: valText,
      meterValue: Number(numVal.toPrecision(3)),
      meterMax: Number(maxSign.toPrecision(3)),
      tone: isCarried ? 'waiting' : 'live',
      statusText: isCarried ? 'Carried charge' : 'Matched margin',
      label: isCarried ? 'Charge vs peak' : 'Magnitude vs peak',
      context: ctx,
    });
  }

  if (focus && isNumber(focus.combined_carried)) {
    const checks = lineage.checks || { rows: [] };
    const checkBit = checks.rows?.length
      ? (checks.all_passed
        ? `${checks.rows.length} verified`
        : `Mismatch at step ${checks.failing_steps.join(', ')}`)
      : 'Trace loss + carried pre-choice ledger';
    const bin = Math.ceil(d.steps.length / 20);
    const spark = [];
    for (let i = 0; i < d.steps.length; i += bin) {
      spark.push(Math.max(...d.steps.slice(i, i + bin).map(s => s.combined_carried ?? 0)));
    }
    const sparkMax = Math.max(1e-6, ...spark);
    out.push({
      key: 'carried',
      kind: 'bars',
      value: plain(focus.combined_carried, 3),
      bars: spark,
      barsMax: sparkMax,
      firstStep: d.steps[0]?.step ?? 0,
      lastStep: d.steps.at(-1)?.step ?? 0,
      label: bin === 1 ? 'Carried ledger' : `Ledger · peak per ${bin} steps`,
      context: checkBit,
    });
  }

  const updatesCount = Math.max(0, d.steps.length - 1);
  const changedBit = focus?.changed_values !== null && focus?.changed_values !== undefined
    ? `${count(focus.changed_values)} weights changed`
    : '';
  out.push({
    key: 'updates',
    kind: 'meter',
    heading: 'Recorded updates',
    value: `${updatesCount}`,
    meterValue: (focus?.step ?? 0) - (d.steps[0]?.step ?? 0),
    meterMax: (d.latest?.step ?? 0) - (d.steps[0]?.step ?? 0),
    label: 'Selected step',
    context: [plural(lineage.runs?.length || 1, 'run'), changedBit].filter(Boolean).join(' · '),
  });

  return out;
}

export function buildHostInspectorModel(lineage, host) {
  const items = [];
  const metersByItem = {};

  // 1. GPU card item
  const card = host?.gpu?.gpus?.find((g) => g.lineage_card) || host?.gpu?.gpus?.[0];
  if (card) {
    const usedGiB = isNumber(card.memory_used_mib) ? Number((card.memory_used_mib / 1024).toFixed(1)) : 0;
    const totalGiB = isNumber(card.memory_total_mib) ? Number((card.memory_total_mib / 1024).toFixed(1)) : 0;
    const freeGiB = Number(Math.max(0, totalGiB - usedGiB).toFixed(1));
    const util = isNumber(card.utilization_pct) ? Math.round(card.utilization_pct) : 0;
    const temp = isNumber(card.temperature_c) ? Math.round(card.temperature_c) : null;
    const power = isNumber(card.power_w) ? `${Math.round(card.power_w)} W` : 'n/a';
    const shortModel = (card.name || `GPU ${card.index}`).replace(/^NVIDIA\s+GeForce\s+/i, '').replace(/^NVIDIA\s+/i, '');
    const vramHigh = totalGiB > 0 && usedGiB / totalGiB > 0.92;
    const hot = temp !== null && temp >= 84;

    items.push({
      id: 'gpu',
      name: `GPU ${card.index} · ${shortModel}`,
      tone: vramHigh || hot ? 'danger' : util > 0 ? 'live' : 'info',
      outcome: `${usedGiB} GiB used, ${totalGiB} GiB available, ${freeGiB} GiB free`,
      facts: [
        { label: 'Processor', value: card.name || `GPU ${card.index}` },
        { label: 'Compute load', value: `${util}% utilization` },
        { label: 'VRAM used', value: `${usedGiB} GiB` },
        { label: 'VRAM available', value: `${totalGiB} GiB (${freeGiB} GiB free)` },
        { label: 'Thermal & power', value: temp !== null ? `${temp} °C · ${power}` : power },
        { label: 'Lineage card', value: card.lineage_card ? 'Bound to active lineage' : 'Shared host GPU' },
      ],
    });
    metersByItem.gpu = [
      { key: 'gpu-util', label: `GPU ${card.index} utilization (%)`, value: util, max: 100 },
      { key: 'gpu-vram', label: `GPU ${card.index} VRAM (GiB)`, value: usedGiB, max: Math.max(1, totalGiB) },
      ...(temp !== null ? [{ key: 'gpu-temp', label: `GPU ${card.index} temperature (°C)`, value: temp, max: 90 }] : []),
    ];
  } else {
    items.push({
      id: 'gpu',
      name: 'Graphics processor',
      tone: 'waiting',
      outcome: host ? 'GPU telemetry unavailable on host' : 'Polling host GPU…',
      facts: [
        { label: 'Status', value: host?.gpu?.error || 'Waiting for /api/host' },
      ],
    });
    metersByItem.gpu = [];
  }

  // 2. Storage volume item
  if (host?.disk?.available && isNumber(host.disk.total) && host.disk.total > 0) {
    const usedGB = Number((host.disk.used / 1e9).toFixed(1));
    const totalGB = Number((host.disk.total / 1e9).toFixed(1));
    const freeGB = Number((host.disk.free / 1e9).toFixed(1));
    const ratio = host.disk.used / host.disk.total;
    items.push({
      id: 'disk',
      name: 'Runs storage volume',
      tone: ratio > 0.94 ? 'danger' : ratio > 0.86 ? 'waiting' : 'live',
      outcome: `${usedGB} GB used, ${totalGB} GB capacity, ${freeGB} GB free`,
      facts: [
        { label: 'Used storage', value: bytes(host.disk.used) },
        { label: 'Total capacity', value: bytes(host.disk.total) },
        { label: 'Free capacity', value: bytes(host.disk.free) },
        { label: 'Scope', value: 'Read-only metadata inspection (reserved-40b sealed)' },
      ],
    });
    metersByItem.disk = [
      { key: 'disk-used', label: 'Workspace volume used (GB)', value: usedGB, max: Math.max(1, totalGB) },
    ];
  }

  // 3. Systemd units & lineage timing item
  const rawUnits = (host?.units || []).filter((u) => u.load !== 'not-found');
  const activeUnits = rawUnits.filter((u) => u.active === 'active').length;
  const failedUnits = rawUnits.filter((u) => u.active === 'failed').length;
  const latest = lineage?.steps?.at(-1);
  const unitFacts = [];
  if (latest?.measured_at) {
    unitFacts.push({ label: `Latest step (${latest.step})`, value: `${ago(latest.measured_at)} (${clockCT(latest.measured_at)})` });
  }
  if (lineage?.status?.pace_seconds) {
    unitFacts.push({ label: 'Median step pace', value: `${duration(lineage.status.pace_seconds)} per step` });
  }
  for (const u of rawUnits) {
    const isTracker = u.name === 'weight-patterns-tracking.service';
    const label = isTracker ? 'MLflow exporter' : humanShortRun(u.name.replace(/\.service$/, ''), lineage?.runs?.[0]?.name);
    const val = !u.available ? 'unavailable' : `${u.active || 'inactive'}${u.sub && u.sub !== u.active ? ` (${u.sub})` : ''}`;
    unitFacts.push({ label, value: val });
  }
  if (!unitFacts.length) {
    unitFacts.push({ label: 'Systemd units', value: 'No active user units bound to this lineage' });
  }
  items.push({
    id: 'units',
    name: 'Systemd & MLflow units',
    tone: failedUnits > 0 ? 'danger' : activeUnits > 0 ? 'live' : 'info',
    outcome: failedUnits > 0 ? `${failedUnits} unit failed` : `${activeUnits} of ${Math.max(1, rawUnits.length)} units active`,
    facts: unitFacts,
  });
  metersByItem.units = rawUnits.length
    ? [{ key: 'units-active', label: 'Active user services', value: activeUnits, max: rawUnits.length }]
    : [];

  return { items, metersByItem };
}
