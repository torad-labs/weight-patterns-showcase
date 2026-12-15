// Live Research & Training Run Monitor — mounted exclusively from official window.Torad React components.

import {
  THEME_OPTIONS, normalizeTheme, themeToLabel,
  plain, clockCT, ago, duration, humanName, humanShortRun, plural, full, isNumber,
} from './format.js';
import { StripChart, LANES, renderLegend, buildChartTipNodes } from './chart.js';
import {
  WORKLIST_FILTERS, verdictToneFor, verdictWordFor, statusToneFor, statusText,
  classifyWorklistItem, buildRunProgressModel, buildLineageReadouts, buildHostInspectorModel,
} from './summary.js';
import {
  buildStepCompareModel, buildEnergyCompareModel, buildAnswerDisclosures,
} from './answer.js';
import {
  renderChecksSection, renderCalibrationSection, renderProvenanceSection, renderStepLogSection,
} from './inspector.js';

const POLL_MS = 10_000;
const HOST_MS = 15_000;
const PROVENANCE_MS = 60_000;
const VIEW_OPTIONS = ['Monitor', 'Queue', 'Exports'];

function stored(key, fallback) {
  try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; }
}

function store(key, text) {
  try {
    if (text === null) localStorage.removeItem(key);
    else localStorage.setItem(key, text);
  } catch { /* ignore private browsing storage failure */ }
}

function initialViewFromLocation() {
  if (location.hash === '#queue') return 'Queue';
  if (location.hash === '#provenance' || location.hash === '#researcher') return 'Exports';
  const saved = stored('torad-monitor-view', 'Monitor');
  if (saved === 'Run queue') return 'Queue';
  if (saved === 'Provenance & exports') return 'Exports';
  return VIEW_OPTIONS.includes(saved) ? saved : 'Monitor';
}

async function getJSON(url, etag) {
  const response = await fetch(url, {
    headers: etag ? { 'If-None-Match': etag } : {},
    cache: 'no-store',
  });
  if (response.status === 304) return { notModified: true };
  if (!response.ok) {
    let message = `${response.status}`;
    try { message = (await response.json()).error || message; } catch { /* retain HTTP code */ }
    throw new Error(message);
  }
  return { data: await response.json(), etag: response.headers.get('ETag') };
}

function snapToAvailableStep(steps, targetNumber) {
  if (!steps?.length) return null;
  let best = steps[0].step;
  for (const s of steps) {
    if (Math.abs(s.step - targetNumber) < Math.abs(best - targetNumber)) best = s.step;
  }
  return best;
}

const R = window.React;
const ReactDOM = window.ReactDOM;
const T = window.Torad;
const h = R.createElement;

function TrajectoryFigure({ lineage, selectedStep, scale, range, onSelectStep }) {
  const canvasRef = R.useRef(null);
  const legendRef = R.useRef(null);
  const chartRef = R.useRef(null);
  const onSelectRef = R.useRef(onSelectStep);
  const lineageRef = R.useRef(lineage);
  onSelectRef.current = onSelectStep;
  lineageRef.current = lineage;

  R.useEffect(() => {
    if (!canvasRef.current) return undefined;
    const instance = new StripChart(canvasRef.current, {
      onSelect: (step, fromUser) => onSelectRef.current?.(step, fromUser),
      tip: (step) => buildChartTipNodes(step, lineageRef.current),
    });
    instance.setOptions({ scale, range });
    chartRef.current = instance;
    if (window.__monitor) window.__monitor.chart = instance;
    return () => {
      instance.destroy();
      chartRef.current = null;
    };
  }, []);

  R.useEffect(() => {
    chartRef.current?.setOptions({ scale, range });
  }, [scale, range]);

  R.useEffect(() => {
    if (!chartRef.current || !lineage) return;
    chartRef.current.selected = selectedStep;
    chartRef.current.update(lineage);
    renderLegend(legendRef.current, lineage);
  }, [lineage]);

  R.useEffect(() => {
    if (!chartRef.current || !lineage) return;
    if (chartRef.current.selected !== selectedStep) {
      chartRef.current.selected = selectedStep;
      chartRef.current.drawCursor();
    }
  }, [selectedStep, lineage]);

  const stepObj = lineage?.steps?.find((s) => s.step === selectedStep) || lineage?.steps?.at(-1);
  const rootName = lineage?.runs?.[0]?.name;
  const stepSummary = stepObj
    ? [
      `Step ${stepObj.step}`,
      `${humanShortRun(stepObj.run, rootName)} (update ${stepObj.generation})`,
      isNumber(stepObj.l_trace) ? `Trace loss ${plain(stepObj.l_trace, 4)}` : null,
      isNumber(stepObj.signed_error) ? `Margin ${plain(stepObj.signed_error, 4)}` : (stepObj.corroborated === 0 ? 'Margin carried' : null),
      clockCT(stepObj.measured_at) || null,
    ].filter(Boolean).join(' · ')
    : 'No step selected';

  return h('figure', { className: 'lm-bench-figure', id: 'trajectory-figure', style: { margin: 0 } },
    h('div', {
      ref: canvasRef,
      className: 'lm-chart-canvas',
      tabIndex: 0,
      role: 'group',
      'aria-label': 'Step trajectory chart. Use left and right arrow keys to move between steps.',
    }),
    h('figcaption', { className: 'lm-bench-footer' },
      h('ul', { ref: legendRef, className: 'lm-chart-legend', 'aria-label': 'Trajectory legend' }),
      h('span', { className: 'lm-bench-step-summary' }, stepSummary)));
}

function buildMetricsNotationItems(lineage) {
  if (!lineage) return [];
  const steps = lineage.steps || [];
  const start = steps[0];
  const refs = Object.fromEntries((lineage.references || []).map((r) => [r.id, r]));
  const lost = steps.filter((s) => s.corroborated === 0).map((s) => s.step);
  const win = lineage.evaluation_window;

  const items = [
    {
      id: 'l_trace',
      title: 'Whole-trace distance (L_trace)',
      body: 'Computational divergence against the fixed reference trace across all layer merges under original tolerance. ' +
        (start && isNumber(start.l_trace)
          ? `Baseline at step ${start.step}: ${plain(start.l_trace, 3)}${refs['checkpoint-390'] ? ` · Checkpoint 390 reference: ${plain(refs['checkpoint-390'].value, 3)}` : ''}.`
          : ''),
    },
  ];
  if (steps.some((s) => isNumber(s.signed_error))) {
    items.push({
      id: 's_pre',
      title: 'Pre-choice descent signed error (s_pre)',
      body: 'Signed projection error at the pre-choice event against target 0. ' +
        (lost.length ? `Unmatched steps charged by carried ledger: ${lost.join(', ')}.` : 'Every measured step in this lineage matched.'),
    });
  }
  if (steps.some((s) => isNumber(s.combined_carried))) {
    items.push({
      id: 'carried',
      title: 'Carried-loss ledger total',
      body: 'L_trace + λ_pre · s_pre² when matched, plus the last measured weighted pre-choice loss whenever the matcher abstains so lost correspondence never mimics progress.',
    });
  }
  items.push({
    id: 'window',
    title: 'Trend window & computational stopping',
    body: win
      ? `Declared trend window: ${win.steps} steps (${win.derivation || win.measured_from || 'declaration'}). A flat trajectory is a valid plateau, not a repair.`
      : 'Training updates differentiate computational traces strictly without answer-text or token losses.',
  });
  return items;
}

function Archive({records}) {
  const [view, update] = R.useState({query: '', filter: 'All', selected: ''});
  const items = records.map(({id, declaration, result}) => ({
    id, title: humanName(id),
    detail: view.query.includes('-') ? id : result?.passes.length ? result.passes.length + (result.passes.length === 1 ? ' pass' : ' passes') : undefined,
    status: result ? 'Result' : 'Declaration', tone: result ? 'info' : 'waiting',
    description: declaration.prediction || declaration.hypothesis || 'See declaration.',
  }));
  const match = records.filter((record, i) =>
    [items[i].title, items[i].detail, items[i].status].join(' ').toLowerCase().includes(view.query.trim().toLowerCase())
    && (view.filter === 'All' || view.filter === items[i].status));
  const active = match.find(r => r.id === view.selected)
    ?? match.findLast(r => r.result?.passes.length) ?? match[0];
  const evidence = active?.result;
  const link = file => '/api/record?path=' + encodeURIComponent(
    'studies/04-round-2-overlap/runs/' + active.id + '/' + file);
  return h(R.Fragment, null,
    h('header', {className:'lm-title-group'},
      h('h1', {className:'t-page'}, 'Research run archive'),
      h('p', {className:'t-meta lm-muted'}, 'Saved declarations and results · no live progress logs in this checkout')),
    h('div', {className:'lm-archive'},
      h('section', {className:'lm-index'},
        h(T.Worklist, {label:'Runs', items, filters:['Result', 'Declaration'], view, onChange:update})),
      active && h('article', {className:'lm-detail', key:active.id},
        h('header', {className:'lm-title-group'},
          h('h2', {className:'t-section'}, humanName(active.id)),
          h('span', {className:'t-output lm-muted'}, active.id)),
        h('nav', {className:'lm-toolbar-links', 'aria-label':'Source records'},
          h(T.TextLink, {href:link('declaration.json')}, 'Declaration'),
          evidence && h(T.TextLink, {href:link('result.json')}, 'Result')),
        !!evidence?.passes.length && h(T.EvidencePlot, {
          title:'Distance to the correct trace', unit:'RMS', defaultValue:String(evidence.best),
          series:evidence.passes.map(p => ({
            id:String(p.pass), label:'Pass ' + p.pass, value:Number(p.distance.toFixed(4)),
            detail:p.pass === evidence.best ? 'Selected checkpoint' : 'Recorded pass'
          })),
          caption:'Lower is closer. A smaller distance does not establish a behavioral repair.',
        }),
        ...[['Hypothesis', active.declaration.hypothesis], ['Finding', evidence?.finding],
            ['Why this direction', active.declaration.why_this_direction]].map(([title, body]) =>
          body && h('section', {key:title}, h('h3', {className:'t-heading'}, title), h('p', {className:'t-ui'}, body))))));
}

function MonitorApp() {
  const initialParams = R.useMemo(() => new URLSearchParams(location.search), []);

  const [theme, setTheme] = R.useState(() => normalizeTheme(
    document.documentElement.dataset.theme || stored('torad-theme', 'day'),
  ));
  const [viewMode, setViewMode] = R.useState(initialViewFromLocation);
  const [archive, setArchive] = R.useState(null);
  const [lineages, setLineages] = R.useState([]);
  const [hydratedMap, setHydratedMap] = R.useState({});
  const [activeId, setActiveId] = R.useState(() => initialParams.get('lineage') || null);
  const [lineage, setLineage] = R.useState(null);
  const [selectedStep, setSelectedStep] = R.useState(() => (
    initialParams.has('step') ? Number(initialParams.get('step')) : null
  ));
  const [followLatest, setFollowLatest] = R.useState(() => !initialParams.has('step'));
  const [scale, setScale] = R.useState(() => (stored('monitor-scale', 'log') === 'linear' ? 'linear' : 'log'));
  const [range, setRange] = R.useState(() => (stored('monitor-range', 'goals') === 'data' ? 'data' : 'goals'));
  const [workView, setWorkView] = R.useState({ query: '', filter: 'All', selected: '' });
  const [inspectorTab, setInspectorTab] = R.useState('gpu');
  const [host, setHost] = R.useState(null);
  const [provenance, setProvenance] = R.useState(null);
  const [answers, setAnswers] = R.useState({ base: null, best: null, current: null });
  const [tableExpanded, setTableExpanded] = R.useState(false);
  const [pollState, setPollState] = R.useState({ ok: true, error: null, lastOkAt: null });
  const [, setClockTick] = R.useState(0);

  const etagsRef = R.useRef(new Map());
  const answerCacheRef = R.useRef(new Map());
  const provenanceTimeRef = R.useRef({ id: null, at: 0 });
  const activeStateRef = R.useRef({ activeId, followLatest, selectedStep });
  activeStateRef.current = { activeId, followLatest, selectedStep };

  // Sync theme to <html data-theme="..."> and localStorage
  R.useEffect(() => {
    document.documentElement.dataset.theme = theme;
    store('torad-theme', theme);
  }, [theme]);

  const handleThemeChange = (label) => {
    setTheme(normalizeTheme(label));
  };

  const handleViewChange = (nextView) => {
    if (!VIEW_OPTIONS.includes(nextView)) return;
    setViewMode(nextView);
    store('torad-monitor-view', nextView);
    const url = new URL(location.href);
    url.hash = nextView === 'Queue' ? 'queue' : nextView === 'Exports' ? 'provenance' : '';
    history.replaceState(null, '', url);
  };

  const selectStep = R.useCallback((stepNum, fromUser = false) => {
    if (stepNum === null || stepNum === undefined) return;
    setSelectedStep((prev) => {
      const steps = lineage?.steps || [];
      const snapped = steps.length ? snapToAvailableStep(steps, stepNum) : stepNum;
      const latestNum = steps.at(-1)?.step;
      const nextFollow = fromUser ? snapped === latestNum : activeStateRef.current.followLatest;
      setFollowLatest(nextFollow);
      const url = new URL(location.href);
      if (nextFollow) url.searchParams.delete('step');
      else url.searchParams.set('step', String(snapped));
      if (activeStateRef.current.activeId) url.searchParams.set('lineage', activeStateRef.current.activeId);
      history.replaceState(null, '', url);
      return snapped ?? prev;
    });
  }, [lineage]);

  const selectLineage = R.useCallback((nextId, switchToMonitor = false) => {
    if (!nextId) return;
    if (switchToMonitor) {
      setViewMode('Monitor');
      store('torad-monitor-view', 'Monitor');
    }
    if (nextId === activeStateRef.current.activeId) {
      if (switchToMonitor) window.scrollTo({ top: 0, behavior: 'auto' });
      return;
    }
    setActiveId(nextId);
    setSelectedStep(null);
    setFollowLatest(true);
    setTableExpanded(false);
    setProvenance(null);
    setAnswers({ base: null, best: null, current: null });
    const url = new URL(location.href);
    url.searchParams.set('lineage', nextId);
    url.searchParams.delete('step');
    if (switchToMonitor) url.hash = '';
    history.replaceState(null, '', url);
  }, []);

  // Poll lineages + active lineage + background queue hydration
  const pollNow = R.useCallback(async () => {
    try {
      const listRes = await getJSON('/api/lineages');
      const list = listRes.data.lineages || [];
      setLineages(list);
      if (!list.length) {
        const saved = await getJSON('/api/archive', etagsRef.current.get('archive'));
        if (!saved.notModified) {
          setArchive(saved.data.records);
          etagsRef.current.set('archive', saved.etag);
        }
      }

      let targetId = activeStateRef.current.activeId;
      const knownIds = new Set(list.map((l) => l.id));
      if (!targetId || !knownIds.has(targetId)) {
        targetId = list[0]?.id ?? null;
        if (targetId !== activeStateRef.current.activeId) {
          setActiveId(targetId);
        }
      }

      if (targetId) {
        const prevEtag = etagsRef.current.get(`active:${targetId}`);
        const linRes = await getJSON(`/api/lineages/${encodeURIComponent(targetId)}`, prevEtag);
        if (!linRes.notModified && linRes.data) {
          if (linRes.etag) etagsRef.current.set(`active:${targetId}`, linRes.etag);
          const data = linRes.data;
          setLineage(data);
          setHydratedMap((prev) => ({ ...prev, [targetId]: data }));
          const stepNums = (data.steps || []).map((s) => s.step);
          const curSel = activeStateRef.current.selectedStep;
          if (activeStateRef.current.followLatest || curSel === null || !stepNums.includes(curSel)) {
            setSelectedStep(stepNums.at(-1) ?? null);
          }
        }
      } else {
        setLineage(null);
      }

      setPollState({ ok: true, error: null, lastOkAt: new Date().toISOString() });

      // Hydrate up to 16 sibling lineages with ETag caching so Torad.Worklist shows exact live/complete/failed states
      const siblings = list.filter((l) => l.id !== targetId).slice(0, 16);
      if (siblings.length) {
        Promise.all(siblings.map(async (item) => {
          try {
            const key = `queue:${item.id}`;
            const res = await getJSON(`/api/lineages/${encodeURIComponent(item.id)}`, etagsRef.current.get(key));
            if (!res.notModified && res.data) {
              if (res.etag) etagsRef.current.set(key, res.etag);
              return [item.id, res.data];
            }
          } catch { /* sibling status stays at previous snapshot */ }
          return null;
        })).then((pairs) => {
          const valid = pairs.filter(Boolean);
          if (valid.length) {
            setHydratedMap((prev) => ({ ...prev, ...Object.fromEntries(valid) }));
          }
        });
      }
    } catch (err) {
      setPollState((prev) => ({ ok: false, error: err.message || 'Connection error', lastOkAt: prev.lastOkAt }));
    }
  }, []);

  const pollHost = R.useCallback(async (idArg) => {
    const id = idArg ?? activeStateRef.current.activeId;
    try {
      const res = await getJSON(`/api/host?lineage=${encodeURIComponent(id || '')}`);
      if (res.data) setHost(res.data);
    } catch { /* main poll reports server reachability */ }
  }, []);

  const pollProvenance = R.useCallback(async (idArg, force = false) => {
    const id = idArg ?? activeStateRef.current.activeId;
    if (!id) return;
    if (!force && provenanceTimeRef.current.id === id && Date.now() - provenanceTimeRef.current.at < PROVENANCE_MS) {
      return;
    }
    try {
      const res = await getJSON(`/api/lineages/${encodeURIComponent(id)}/provenance`);
      if (res.data && id === activeStateRef.current.activeId) {
        provenanceTimeRef.current = { id, at: Date.now() };
        setProvenance(res.data);
      }
    } catch { /* provenance remains null */ }
  }, []);

  // Re-fetch when activeId changes
  R.useEffect(() => {
    etagsRef.current.delete(`active:${activeId}`);
    pollNow();
    pollHost(activeId);
    if (activeId) pollProvenance(activeId, true);
  }, [activeId]);

  // Set up polling intervals respecting document visibility and reduced motion / stillness
  R.useEffect(() => {
    let pollTimer = null;
    let hostTimer = null;
    let clockTimer = null;
    const start = () => {
      clearInterval(pollTimer);
      clearInterval(hostTimer);
      clearInterval(clockTimer);
      pollTimer = setInterval(pollNow, POLL_MS);
      hostTimer = setInterval(() => pollHost(), HOST_MS);
      clockTimer = setInterval(() => setClockTick((n) => (n + 1) % 10000), 15_000);
    };
    const stop = () => {
      clearInterval(pollTimer);
      clearInterval(hostTimer);
      clearInterval(clockTimer);
    };
    const onVis = () => {
      if (document.hidden) stop();
      else {
        pollNow();
        pollHost();
        start();
      }
    };
    start();
    document.addEventListener('visibilitychange', onVis);
    return () => {
      stop();
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [pollNow, pollHost]);

  // Fetch written answer records for Start, Lowest L_trace, and Selected steps
  R.useEffect(() => {
    if (!lineage || !lineage.steps?.length || selectedStep === null) {
      setAnswers({ base: null, best: null, current: null });
      return undefined;
    }
    const hasAnyAnswer = lineage.steps.some((s) => s.answer?.available || s.answer?.descent_op);
    if (!hasAnyAnswer) {
      setAnswers({ base: null, best: null, current: null });
      return undefined;
    }
    let cancelled = false;
    const lid = lineage.id;
    const baseStep = lineage.steps[0].step;
    const traced = lineage.steps.filter((s) => isNumber(s.l_trace));
    const bestObj = traced.reduce((a, b) => (a === null || b.l_trace < a.l_trace ? b : a), null);
    const bestStep = bestObj?.step ?? baseStep;
    const curStep = selectedStep;

    const loadStepAnswer = async (stepNum) => {
      const key = `${lid}:${stepNum}`;
      if (answerCacheRef.current.has(key)) return answerCacheRef.current.get(key);
      const res = await getJSON(`/api/lineages/${encodeURIComponent(lid)}/steps/${stepNum}/answer`);
      if (res.data?.available) answerCacheRef.current.set(key, res.data);
      return res.data;
    };

    Promise.all([
      loadStepAnswer(baseStep),
      bestStep !== baseStep ? loadStepAnswer(bestStep) : Promise.resolve(null),
      curStep !== baseStep ? loadStepAnswer(curStep) : Promise.resolve(null),
    ]).then(([baseRec, bestRec, curRec]) => {
      if (cancelled) return;
      setAnswers({
        base: baseRec,
        best: bestStep === baseStep ? baseRec : bestRec,
        current: curStep === baseStep ? baseRec : curRec,
      });
    }).catch(() => {
      if (!cancelled) setAnswers({ base: null, best: null, current: null });
    });

    return () => { cancelled = true; };
  }, [lineage, selectedStep]);

  // Expose diagnostic handle
  R.useEffect(() => {
    window.__monitor = {
      ...(window.__monitor || {}),
      theme,
      viewMode,
      activeId,
      lineage,
      selectedStep,
      LANES,
      full,
    };
  }, [theme, viewMode, activeId, lineage, selectedStep]);

  // ---------- Derived view models ----------

  const bar = h(T.Bar, {
    home: window.Workspaces.home,
    current: 'Queue',
    links: window.Workspaces.links,
    tools: h(T.Choice, {
      label: 'Theme',
      options: THEME_OPTIONS,
      value: themeToLabel(theme),
      onChange: handleThemeChange,
    }),
  });

  const workItems = lineages.map((item) => classifyWorklistItem(
    item,
    item.id === lineage?.id ? lineage : hydratedMap[item.id],
    item.id === activeId && viewMode === 'Monitor',
  ));

  const tonePriority = { danger: 0, live: 1, waiting: 2, info: 3 };
  const sortedLineageChips = [...workItems].sort((a, b) => {
    if (Boolean(b.working) !== Boolean(a.working)) return b.working ? 1 : -1;
    const pa = tonePriority[a.tone] ?? 4;
    const pb = tonePriority[b.tone] ?? 4;
    return pa - pb;
  });

  const steps = lineage?.steps || [];
  const firstStepNum = steps[0]?.step ?? 0;
  const lastStepNum = steps.at(-1)?.step ?? 0;
  const currentStepObj = steps.find((s) => s.step === selectedStep) || steps.at(-1) || null;
  const currentStepNum = currentStepObj?.step ?? 0;
  const isAtLatest = steps.length > 0 && currentStepNum === lastStepNum;

  const statusObj = lineage?.status;
  const statusWords = statusObj ? statusText(statusObj, steps.at(-1)?.step) : { headline: 'Loading lineages…', sub: '' };
  const isWorking = statusObj?.state === 'running' || statusObj?.state === 'stopping';
  const anyQueueWorking = workItems.some((item) => item.working);
  const connectionTone = !pollState.ok ? 'danger' : (pollState.lastOkAt ? 'live' : 'info');

  const badExit = statusObj?.exit && isNumber(statusObj.exit.exit_code) && statusObj.exit.exit_code !== 0;
  const showFailureNotice = Boolean(lineage && (statusObj?.state === 'failed' || badExit));
  const runProgressModel = buildRunProgressModel(lineage);
  const readouts = buildLineageReadouts(lineage, currentStepObj);
  const stepCompare = buildStepCompareModel(lineage, currentStepNum);

  const tracedSteps = steps.filter((s) => isNumber(s.l_trace));
  const bestStepObj = tracedSteps.reduce((a, b) => (a === null || b.l_trace < a.l_trace ? b : a), null);
  const startRef = (lineage?.references || []).find((r) => r.id === 'start');
  const energyCompare = steps.length ? buildEnergyCompareModel({
    base: answers.base,
    best: answers.best,
    current: answers.current,
    baseStep: firstStepNum,
    bestStep: bestStepObj?.step ?? firstStepNum,
    currentStep: currentStepNum,
    startName: startRef?.short || 'Start',
  }) : null;
  const answerDisclosures = steps.length ? buildAnswerDisclosures({
    base: answers.base,
    best: answers.best,
    current: answers.current,
    baseStep: firstStepNum,
    bestStep: bestStepObj?.step ?? firstStepNum,
    currentStep: currentStepNum,
  }) : [];

  const hostModel = buildHostInspectorModel(lineage, host);
  const validInspectorId = hostModel.items.some((i) => i.id === inspectorTab) ? inspectorTab : (hostModel.items[0]?.id || 'gpu');
  const activeMeters = hostModel.metersByItem[validInspectorId] || [];
  const notationItems = buildMetricsNotationItems(lineage);


  // ---------- Reusable workspace blocks ----------

  const worklistSection = h(T.Section, {
    kind: 'worklist',
    asks: 'Which training lineages are available on disk?',
    title: 'Run queue',
  },
  h(T.Worklist, {
    label: 'Lineages',
    items: workItems,
    filters: WORKLIST_FILTERS,
    view: workView,
    onChange: setWorkView,
    onAction: (id) => selectLineage(id, true),
    empty: 'No training lineages with progress.jsonl found',
  }));

  const shortBadgeText = lineage?.verdict
    ? (lineage.verdict.tone === 'watch' ? 'Carried charge'
      : lineage.verdict.tone === 'good' ? 'Verified gain'
        : lineage.verdict.tone === 'bad' ? 'Regressed' : verdictWordFor(lineage.verdict.tone))
    : null;
  const fullDiagnosisText = [showFailureNotice ? null : statusWords.sub, ...(lineage?.verdict?.detail || [])].filter(Boolean).join(' ');

  const statusAndVerdictBlock = lineage && h('div', { className: 'lm-stack' },
    showFailureNotice && h(T.Notice, {
      tone: 'danger',
      title: statusWords.headline,
      action: h(T.Button, {
        tone: 'outline',
        onClick: () => handleViewChange('Exports'),
      }, 'Inspect exit record'),
    },
    `${statusWords.sub}${statusObj?.exit ? ` Exit code ${statusObj.exit.exit_code}: ${statusObj.exit.reason}.` : ''}`),

    !showFailureNotice && runProgressModel && h(T.RunProgress, runProgressModel),

    h('div', { className: 'lm-run-context' },
      h('div', { className: 'lm-verdict-head' },
        h('div', { className: 'lm-status-line' },
          lineage.member && h('strong', { className: 't-heading' }, humanName(lineage.member)),
          !showFailureNotice && h(T.Status, { tone: statusToneFor(statusObj), working: isWorking }, statusWords.headline),
          shortBadgeText && (viewMode === 'Exports' || !readouts.some(r => r.statusText === shortBadgeText)) && h(T.Badge, { tone: verdictToneFor(lineage.verdict.tone) }, shortBadgeText)),
        lineage.runs?.length > 1 && h('div', { className: 'lm-chain-pills', 'aria-label': 'Stitched run segments' },
          lineage.runs.map((run) => {
            const join = (lineage.joins || []).find((j) => j.child === run.name);
            const badJoin = join ? (join.remeasure ? !join.remeasure.identical : join.offsets_agree === false) : false;
            const liveSeg = isWorking && statusObj?.run === run.name;
            const spanText = isNumber(run.first_step) && isNumber(run.last_step)
              ? `steps ${run.first_step}–${run.last_step}`
              : 'pending';
            return h('span', {
              key: run.name,
              className: 'lm-chain-pill t-datum',
              'data-active': liveSeg ? 'true' : undefined,
              'data-bad': badJoin ? 'true' : undefined,
            },
            `${humanShortRun(run.name, lineage.runs[0]?.name)} (${spanText})`);
          }))),

      (fullDiagnosisText || (lineage.verdict?.facts?.length || 0) > 0 || lineage.words) && h(T.Disclosure, {
        title: 'Lineage diagnosis',
      },
      h('div', { className: 'lm-prov-body' },
        fullDiagnosisText && h('p', { className: 't-body lm-muted' }, fullDiagnosisText),
        h('p', { className: 't-code lm-faint' }, `Lineage directory: ${lineage.id}`),
        lineage.verdict?.facts?.length > 0 && h('ul', { className: 'lm-facts-list t-body' },
          lineage.verdict.facts.map((fact) => h('li', { key: fact }, fact))),
        lineage.words && h('p', { className: 't-body lm-muted' },
          `Read-only written diagnostic: ${lineage.words.text}${lineage.words.adds_at_text ? ` Adds descent at steps ${lineage.words.adds_at_text}.` : ''}`)))));

  const readingsSection = lineage && readouts.length > 0 && h('section', {
    className: 'lm-readings-grid',
    'aria-label': 'Lineage readings',
  },
  readouts.map((r) => {
    const headline = h('div', { className: 'lm-reading' },
      h('span', { className: 't-title' }, r.statusText || r.heading || r.label),
      h('strong', { className: 't-section' }, r.value));
    if (r.kind === 'bars') {
      return h('div', { key: r.key, className: 'lm-metric-card' }, headline,
        h(T.Bars, { label: r.label, values: r.bars, max: r.barsMax }),
        h('div', { className: 'lm-bars-axis t-output' },
          h('span', null, `Steps ${r.firstStep}–${r.lastStep}`),
          h('span', null, r.context)));
    }
    return h('div', { key: r.key, className: 'lm-metric-card' }, headline,
      h('div', null, r.meterMax > 0 && h(T.Meter, {
        label: r.label, value: r.meterValue, max: r.meterMax,
      })),
      r.statusText ? h(T.Status, { tone: r.tone }, r.context)
        : h('span', { className: 't-body lm-muted' }, r.context));
  }));

  const trajectorySection = lineage && h(T.Section, {
    kind: 'figure',
    asks: 'Step-by-step computational trace loss & pre-choice margin',
    title: 'Trace trajectory',
  },
  h('div', { className: 'lm-controls-top' },
      h('div', { className: 'lm-choice-pair' },
        h(T.Choice, {
          label: 'Loss scale',
          options: ['Log', 'Linear'],
          value: scale === 'linear' ? 'Linear' : 'Log',
          onChange: (next) => {
            const val = next === 'Linear' ? 'linear' : 'log';
            setScale(val);
            store('monitor-scale', val);
          },
        }),
        h(T.Choice, {
          label: 'Vertical range',
          options: ['Reference', 'Data'],
          value: range === 'data' ? 'Data' : 'Reference',
          onChange: (next) => {
            const val = next === 'Data' ? 'data' : 'goals';
            setRange(val);
            store('monitor-range', val);
          },
        })),
      steps.length > 1 && h('div', { className: 'lm-choice-pair' },
        h(T.Stepper, {
          label: 'Step',
          min: firstStepNum,
          max: lastStepNum,
          value: currentStepNum,
          onChange: (n) => selectStep(n, true),
        }),
        h(T.Button, {
          tone: isAtLatest && followLatest ? 'quiet' : 'primary',
          disabled: isAtLatest && followLatest,
          onClick: () => selectStep(lastStepNum, true),
        }, isAtLatest && followLatest ? `Latest (${lastStepNum})` : `Jump to ${lastStepNum}`))),
  h(TrajectoryFigure, {
    lineage,
    selectedStep: currentStepNum,
    scale,
    range,
    onSelectStep: selectStep,
  }));

  const comparisonSection = lineage && stepCompare && h(T.Section, {
    kind: 'figure',
    asks: 'How does the selected step compare against stock and lowest loss?',
    title: 'Checkpoint & energy comparison',
  },
  h(T.Compare, {
    label: 'Computational trace metrics across checkpoints',
    columns: stepCompare.columns,
    rows: stepCompare.rows,
    value: stepCompare.value,
    onChange: (colLabel) => {
      const target = stepCompare.stepByColumn[colLabel];
      if (isNumber(target)) selectStep(target, true);
    },
  }),
  energyCompare && h('div', { className: 'lm-stack' },
    h('p', { className: 't-meta lm-muted' },
      'Energy balance · read-only comparison in joules'),
    h(T.Compare, {
      label: 'Written energy balance (J)',
      columns: energyCompare.columns,
      rows: energyCompare.rows,
      value: energyCompare.value,
      onChange: (colLabel) => {
        const target = energyCompare.stepByColumn[colLabel];
        if (isNumber(target)) selectStep(target, true);
      },
    })));

  const recordDetails = lineage && h(R.Fragment, null,
  answerDisclosures.map((item) => h(T.Disclosure, { key: item.id, title: item.title },
    h('div', { className: 'lm-prov-body' },
      h(T.Code, { label: item.codeLabel }, item.content)))),
  h(T.Disclosure, { title: 'Metrics & computational notation' },
    h('div', { className: 'lm-prov-body' },
      notationItems.map((n) => h('div', { key: n.id, className: 'lm-claim' },
        h('strong', { className: 't-title' }, n.title),
        h('p', { className: 't-body lm-muted' }, n.body))))));

  const hostSection = h(T.Section, {
    kind: 'figure',
    asks: 'What hardware and services back this lineage?',
    title: 'Host & device inspector',
  },
  h(T.Inspector, {
    label: 'Host resource',
    items: hostModel.items,
    value: validInspectorId,
    onChange: setInspectorTab,
  },
  h('div', { className: 'lm-meters-stack' },
    activeMeters.length > 0
      ? activeMeters.map((m) => h(T.Meter, {
        key: m.key,
        label: m.label,
        value: m.value,
        max: m.max,
      }))
      : h('p', { className: 't-body lm-muted' }, 'Select a host resource to inspect live capacity readings.'))));

  if (!lineages.length && archive?.length && pollState.ok) {
    return h(T.Page, { kind: 'workspace', bar }, h(Archive, { records: archive }));
  }
  return h(T.Page, { kind: 'workspace', bar },
    // Workspace masthead
    h('div', { className: 'lm-masthead' },
      h('div', { className: 'lm-title-group' },
        h('h1', { className: 't-page' }, 'Research run queue & lineage monitor'),
        h('div', { className: 'lm-status-line' },
          h(T.Status, { tone: connectionTone, working: pollState.ok && anyQueueWorking },
            !pollState.ok
              ? 'Monitor offline'
              : anyQueueWorking
                ? 'Live · training active'
                : pollState.lastOkAt
                  ? `Connected · polled ${ago(pollState.lastOkAt)}`
                  : 'Connecting…'),
          h('span', { className: 't-meta lm-muted' },
            lineages.length
              ? `${plural(lineages.length, 'lineage')} indexed · Chicago time (CT)`
              : 'Scanning local run directories…'))),
      h(T.Choice, {
        label: 'View',
        options: VIEW_OPTIONS,
        value: viewMode,
        onChange: handleViewChange,
      })),

    // Offline alert notice
    !pollState.ok && h(T.Notice, {
      tone: 'danger',
      title: 'Monitor server unreachable',
      action: h(T.Button, { tone: 'outline', onClick: pollNow }, 'Retry now'),
    }, `Could not reach ${location.origin} (${pollState.error || 'network error'}). Retrying every ${POLL_MS / 1000} seconds.`),

    // Keep the active lineage and its disposition together.
    lineages.length > 0 && h('div', { className: 'lm-lineage-strip', role: 'region', 'aria-label': 'Indexed lineages' },
      h('label', { className: 'lm-lineage-select t-title' }, 'Lineage',
        h('select', { value: activeId, onChange: e => selectLineage(e.target.value) },
          sortedLineageChips.map(item => h('option', { key: item.id, value: item.id }, item.title)))),
      h('div', { className: 'lm-lineage-pills' },
        sortedLineageChips.map((item) => h('button', {
          key: item.id,
          type: 'button',
          className: 'lm-lineage-pill t-body',
          'aria-pressed': item.id === activeId ? 'true' : 'false',
          onClick: () => selectLineage(item.id),
        },
        h(T.Status, { tone: item.tone, working: item.working }, item.title)))),
      viewMode !== 'Queue' && statusAndVerdictBlock),

    // Empty state when zero runs exist
    !lineages.length && pollState.ok && pollState.lastOkAt && h(T.EmptyState, {
      title: 'No training lineages found',
    }, 'No run folder containing progress.jsonl was discovered in the configured runs directory.'),

    // View 1: Monitor (complete workspace: Readings + Widescreen Trajectory & Compare + Host Inspector + Queue)
    lineages.length > 0 && viewMode === 'Monitor' && h(R.Fragment, null,
      readingsSection,
      h('div', { className: 'lm-wide-grid' },
        trajectorySection,
        comparisonSection),
      recordDetails,
      hostSection,
      worklistSection,
      lineage && h('div', { className: 'lm-panel' },
        h('div', { className: 'lm-controls-top' },
          h('span', { className: 't-body lm-muted' },
            'Full-precision step log, gradient calibration cone, and SHA-256 verification manifests.'),
          h(T.Button, {
            tone: 'outline',
            onClick: () => {
              handleViewChange('Exports');
              window.scrollTo({ top: 0, behavior: 'auto' });
            },
          }, 'Open provenance & step log')))),

    // View 2: Queue focused view
    lineages.length > 0 && viewMode === 'Queue' && h(R.Fragment, null,
      worklistSection,
      readingsSection,
      lineage && h('div', { className: 'lm-toolbar-links' },
        h(T.Button, {
          tone: 'primary',
          onClick: () => handleViewChange('Monitor'),
        }, `Inspect ${humanName(lineage.id)} trajectory`),
        h(T.Button, {
          tone: 'outline',
          onClick: () => handleViewChange('Exports'),
        }, 'Provenance & SHA-256 records'))),

    // View 3: Provenance, calibration cone, record checks & step log
    viewMode === 'Exports' && lineage && h(R.Fragment, null,
      renderStepLogSection(h, T, {
        lineage,
        selectedStep: currentStepNum,
        onSelectStep: selectStep,
        expanded: tableExpanded,
        onToggleExpanded: () => setTableExpanded((v) => !v),
      }),
      renderChecksSection(h, T, lineage),
      renderCalibrationSection(h, T, provenance),
      renderProvenanceSection(h, T, provenance, lineage)),

    h('footer', { className: 'lm-colophon t-meta' },
      'Read-only observability workspace over local metadata records (reserved-40b sealed) · Times in Chicago time (CT).'));
}

const rootNode = document.getElementById('root');
if (rootNode) {
  ReactDOM.createRoot(rootNode).render(h(MonitorApp));
}
