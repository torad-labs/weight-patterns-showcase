#!/usr/bin/env python3
"""Browse three computational paths across the measured attention and feed-forward merges."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

sys.path.insert(0, str(_THIS_DIR.parent / "shared"))
from trace_snapshot import _parse_compare_arg, build_compact_reference, build_snapshot
from torad_kit import TORAD_HEAD_INCLUDES, try_serve_torad_asset

RUNS = _THIS_DIR.parents[1] / "studies/04-round-2-overlap/runs"
DEFAULT_RUN = RUNS / "io-influence-path-localized"
DEFAULT_COMPARISON = RUNS / "io-influence-path-clean60-c-livediff"

_SHARED_CORE_JS = r"""
const KNOWN_RUNS = {
  "io-influence-path-localized": "Localized I/O Influence Path · v6",
  "io-influence-path-clean60-multipass": "Clean-60 Multi-Pass · v7",
  "io-influence-path-clean60-c-livediff": "Clean-60 Live Differential · Run C",
  "io-influence-path-clean60-v6": "Clean-60 Single-Pass · Run A",
  "layerwise-harmony-clean60-v3-69core-fisher": "Layerwise Harmony v3 · 69-Core Fisher",
  "layerwise-harmony-clean60-v4-69core-stock-deadzone": "Layerwise Harmony v4 · Stock Dead-Zone"
};

const SHORT_RUNS = {
  "io-influence-path-localized": "Localized Path v6",
  "io-influence-path-clean60-multipass": "Clean-60 v7",
  "io-influence-path-clean60-c-livediff": "Clean-60 Run C",
  "io-influence-path-clean60-v6": "Clean-60 Run A",
  "layerwise-harmony-clean60-v1": "Harmony v1",
  "layerwise-harmony-clean60-v2": "Harmony v2",
  "layerwise-harmony-clean60-v3-69core-fisher": "Harmony v3 · 69-Core",
  "layerwise-harmony-clean60-v4-69core-stock-deadzone": "Harmony v4 · Dead-Zone"
};

function readInitialTheme() {
  try {
    const saved = (localStorage.getItem("torad-theme") || "").toLowerCase();
    if (saved === "day" || saved === "night" || saved === "temple") return saved;
  } catch (_e) {}
  const attr = (document.documentElement.getAttribute("data-theme") || "").toLowerCase();
  if (attr === "day" || attr === "night" || attr === "temple") return attr;
  return "day";
}

function applyThemeAttr(next) {
  const raw = String(next || "").toLowerCase();
  const t = (raw === "night" || raw === "temple") ? raw : "day";
  document.documentElement.setAttribute("data-theme", t);
  try { localStorage.setItem("torad-theme", t); } catch (_e) {}
  return t;
}

function shortRun(s) {
  if (!s) return "Active model";
  if (SHORT_RUNS[s]) return SHORT_RUNS[s];
  const h = humanRun(s);
  return h.length > 26 ? h.slice(0, 25) + "…" : h;
}

function humanRun(s) {
  if (!s) return "3-Trace Computational Proof";
  if (KNOWN_RUNS[s]) return KNOWN_RUNS[s];
  return String(s)
    .replace(/^io-influence-path-/, "I/O Influence · ")
    .replace(/^layerwise-harmony-/, "Layerwise Harmony · ")
    .replace(/clean60/gi, "Clean-60")
    .replace(/69core/gi, "69-Core")
    .replace(/-/g, " ")
    .replace(/\b([a-z])/g, (m) => m.toUpperCase());
}

function humanRole(mat) {
  if (!mat) return "Block";
  if (mat === "0a") return "Layer 0 Attention · Prefix control";
  const l = parseInt(mat, 10);
  const k = String(mat).endsWith("a") ? "Attention" : "Feedforward";
  const stage = l <= 7 ? "Early" : l <= 19 ? "Mid-early" : l <= 28 ? "Mid-late" : "Decision";
  return "Layer " + (Number.isFinite(l) ? l : "") + " " + k + " · " + stage;
}

function humanPhase(ph, st) {
  const r = String(ph || st || "").trim();
  if (!r) return "Active";
  if (r === "complete") return "Completed";
  return r
    .replace(/^pass_(\d+)_building/, "Pass $1 solving blocks")
    .replace(/^pass0_/, "Capturing baseline traces · ")
    .replace(/^starting_pass0$/, "Starting baseline trace capture")
    .replace(/_/g, " ");
}

function humanStop(reason) {
  if (!reason) return "";
  const r = String(reason);
  if (r.includes("wrong_trace_approximated_correct_trace")) return "Stopped naturally: wrong trace approximated spotless correct trace";
  if (r.includes("fixed_point")) return "Stopped naturally: BF16 weight fixed point reached";
  if (r.includes("stopped_getting_closer")) return "Stopped: no further approach to the correct trace";
  if (r.includes("consecutive") || r.includes("plateau") || r.includes("not_closer")) return "Stopped naturally: distance to correct trace settled";
  return "Stop signal: " + r.replace(/_/g, " ");
}

function fmtPct(v, signed) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  return (signed && v > 0 ? "+" : "") + v.toFixed(1) + "%";
}

function fmtNum(v, digits) {
  const d = digits === undefined ? 4 : digits;
  return (typeof v === "number" && Number.isFinite(v)) ? v.toFixed(d) : "—";
}

function distToCorrectAt(p, i, h1) {
  const g = Math.max(0, Number((p.g || [])[i] || 0));
  if (i === 0) return Math.max(0, Number(p.control_0a_diff || 0));
  if (g === 0) return 0;
  const sqArr = h1 ? (p.h1_sq || []) : (p.sq || []);
  const sqv = sqArr[i];
  if (typeof sqv === "number" && Number.isFinite(sqv)) {
    return g * Math.sqrt(Math.max(0, 1 - sqv / 100));
  }
  const wArr = h1 ? (p.h1_w || []) : (p.w || []);
  const wv = wArr[i];
  if (typeof wv === "number" && Number.isFinite(wv)) {
    const o = h1 ? 0 : Number((p.o || [])[i] || 0);
    return Math.sqrt(Math.max(0, Math.pow((1 - wv) * g, 2) + o * o));
  }
  return null;
}

function pathSummary(p, h1) {
  const nDone = Number(p.n_done || 0);
  const gArr = p.g || [];
  const wArr = h1 ? (p.h1_w || []) : (p.w || []);
  const sqArr = h1 ? (p.h1_sq || []) : (p.sq || []);
  let sOrig = 0, sLive = 0, cnt = 0, sAllOrig = 0, cntAll = 0;
  for (let i = 1; i < gArr.length; i++) {
    const g = Number(gArr[i] || 0);
    if (g > 0) { sAllOrig += g * g; cntAll += 1; }
  }
  for (let i = 1; i < nDone; i++) {
    const g = Number(gArr[i] || 0);
    if (g <= 0 || (typeof wArr[i] !== "number" && typeof sqArr[i] !== "number")) continue;
    const d = distToCorrectAt(p, i, h1);
    if (d === null) continue;
    sOrig += g * g;
    sLive += d * d;
    cnt += 1;
  }
  const rmsAllOrig = cntAll > 0 ? Math.sqrt(sAllOrig / cntAll) : 0;
  if (!cnt || sOrig <= 0) return { count: 0, rmsOrig: rmsAllOrig, rmsLive: 0, closedFrac: 0 };
  const rmsOrig = Math.sqrt(sOrig / cnt);
  const rmsLive = Math.sqrt(sLive / cnt);
  return { count: cnt, rmsOrig, rmsLive, closedFrac: (rmsOrig - rmsLive) / rmsOrig };
}

function buildCausalSteps(nDone, nTotal) {
  const n = Math.max(1, nTotal || 70);
  return [
    { name: "0a prefix lock", end: 1, state: nDone >= 1 ? "done" : "active" },
    { name: "0f–19a early relay", end: 39, state: nDone > 38 ? "done" : nDone >= 1 ? "active" : "next" },
    { name: "19f–28f mid-late", end: 58, state: nDone > 57 ? "done" : nDone > 38 ? "active" : "next" },
    { name: "29a–34f decision", end: n, state: nDone >= n ? "done" : nDone > 57 ? "active" : "next" }
  ];
}

function computeFigureGeometry(opts) {
  const { path, activeRefs, h1, showCorrLive, showPre, showOrth, cw, vh } = opts;
  const m = path.m || [];
  const n = m.length || 70;
  const nDone = Number(path.n_done || 0);
  const bArr = path.b || [];
  const gArr = path.g || [];
  const wArr = h1 ? (path.h1_w || []) : (path.w || []);
  const sqArr = h1 ? (pSq(path, true)) : (pSq(path, false));
  const wpArr = path.wp || [];
  const oArr = path.o || [];
  const cArr = h1 ? (path.h1_c || []) : (path.c || []);
  const cdArr = h1 ? (path.h1_cd || []) : (path.cd || []);
  const dwArr = path.dw || [];
  const accArr = path.acc || [];

  function pSq(p, isH1) { return isH1 ? (p.h1_sq || []) : (p.sq || []); }

  const width = Math.max(280, Math.round(cw || 960));
  const compact = width < 640;
  const wide = width >= 1350;
  const height = opts.fitHeight || (wide
    ? Math.max(430, Math.min(540, Math.round((vh || 1080) * 0.34)))
    : (compact ? 332 : Math.max(360, Math.min(430, Math.round((vh || 900) * 0.42)))));
  const tf = wide ? 16 : 13;
  const ef = wide ? 16 : 13;
  const L = compact ? 48 : 58;
  const R = width - (compact ? 16 : wide ? 200 : 168);
  const W = Math.max(180, R - L);
  const T = 26;
  const B = Math.round(height * 0.69);
  const H = Math.max(120, B - T);
  const S_T = B + 44;
  const S_B = height - 16;
  const S_H = Math.max(28, S_B - S_T);
  const xOf = (i) => L + (n > 1 ? (i / (n - 1)) * W : 0);

  const baseAt = (i) => Number(bArr[i] !== undefined ? bArr[i] : 0.5);
  const gapAt = (i) => Math.max(0, Number(gArr[i] || 0));
  const yC = (i) => baseAt(i);
  const yW = (i) => baseAt(i) - gapAt(i);
  const hasSolved = (i) => i < nDone && (typeof wArr[i] === "number" || typeof sqArr[i] === "number");
  const yL = (i) => {
    if (!hasSolved(i)) return null;
    const d = distToCorrectAt(path, i, h1);
    return d === null ? null : baseAt(i) - d;
  };
  const yP = (i) => (i < nDone && typeof wpArr[i] === "number")
    ? baseAt(i) - Math.max(0, (1 - wpArr[i]) * gapAt(i))
    : null;
  const yCL = (i) => (i < nDone && typeof cArr[i] === "number")
    ? baseAt(i) + (cArr[i] - 1) * gapAt(i)
    : null;

  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const yc = yC(i), yw = yW(i);
    lo = Math.min(lo, yw, yc);
    hi = Math.max(hi, yw, yc);
    if (i < nDone) {
      const yl = yL(i);
      if (yl !== null) {
        lo = Math.min(lo, yl);
        hi = Math.max(hi, yl);
        if (showOrth) {
          const os = Number(oArr[i] || 0) * 0.5;
          lo = Math.min(lo, yl - os);
          hi = Math.max(hi, yl + os);
        }
      }
      if (showCorrLive) {
        const ycl = yCL(i);
        if (ycl !== null) {
          const cs = Number(cdArr[i] || 0) * 0.5;
          lo = Math.min(lo, ycl - cs);
          hi = Math.max(hi, ycl + cs);
        }
      }
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) { lo = 0; hi = 1.5; }
  const pad = (hi - lo) * 0.085;
  const yMin = lo < 0 ? lo - pad : Math.max(0, lo - pad);
  const yMax = hi + pad;
  const yOf = (v) => B - ((v - yMin) / Math.max(yMax - yMin, 1e-9)) * H;

  const yStep = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5].find((s) => s >= (yMax - yMin) / 4.5) || 0.5;
  const yTicks = [];
  for (let tv = Math.ceil(yMin / yStep) * yStep; tv <= yMax + 1e-6; tv += yStep) {
    const py = yOf(tv);
    if (py >= T + 12 && py <= B - 2) yTicks.push({ py, label: tv.toFixed(2) });
  }

  const xStep = wide ? 2 : (width >= 1100 ? 5 : (compact ? 14 : 10));
  const xTicks = [];
  for (let i = 0; i < n; i += xStep) xTicks.push(i);
  if (xTicks[xTicks.length - 1] !== n - 1) {
    if (xOf(n - 1) - xOf(xTicks[xTicks.length - 1]) < 32) xTicks.pop();
    xTicks.push(n - 1);
  }

  const ptsC = [], ptsW = [], ptsL = [], ptsPre = [], ptsCL = [];
  const cTop = [], cBot = [], oTop = [], oBot = [], clTop = [], clBot = [], pts = [];
  for (let i = 0; i < n; i++) {
    const px = xOf(i);
    const pxS = px.toFixed(1);
    const yc = yOf(yC(i));
    const yw = yOf(yW(i));
    ptsC.push(pxS + "," + yc.toFixed(1));
    ptsW.push(pxS + "," + yw.toFixed(1));
    let ylPx = null;
    const yv = yL(i);
    if (yv !== null) {
      ylPx = yOf(yv);
      ptsL.push(pxS + "," + ylPx.toFixed(1));
      cTop.push(pxS + "," + ylPx.toFixed(1));
      cBot.unshift(pxS + "," + yw.toFixed(1));
      if (showOrth) {
        const os = Number(oArr[i] || 0) * 0.5;
        oTop.push(pxS + "," + yOf(Math.min(yMax, yv + os)).toFixed(1));
        oBot.unshift(pxS + "," + yOf(Math.max(yMin, yv - os)).toFixed(1));
      }
    }
    if (showPre) {
      const ypv = yP(i);
      if (ypv !== null) ptsPre.push(pxS + "," + yOf(ypv).toFixed(1));
    }
    if (showCorrLive) {
      const ycv = yCL(i);
      if (ycv !== null) {
        ptsCL.push(pxS + "," + yOf(ycv).toFixed(1));
        const cs = Number(cdArr[i] || 0) * 0.5;
        clTop.push(pxS + "," + yOf(Math.min(yMax, ycv + cs)).toFixed(1));
        clBot.unshift(pxS + "," + yOf(Math.max(yMin, ycv - cs)).toFixed(1));
      }
    }
    pts.push({ px, yc, yw, yl: ylPx });
  }

  const refLines = [];
  const callouts = [];
  (activeRefs || []).slice(0, 2).forEach((rs, rIdx) => {
    const rp = rs.path;
    const rn = Math.min(n, Number(rp.n_done || 0));
    const rPts = [];
    let lastY = null;
    for (let i = 0; i < rn; i++) {
      if (i === 0) {
        lastY = yOf(baseAt(0));
        rPts.push(xOf(0).toFixed(1) + "," + lastY.toFixed(1));
        continue;
      }
      const rg = Number((rp.g || [])[i] || 0);
      const rd = distToCorrectAt(rp, i, false);
      if (rg > 0 && rd !== null) {
        lastY = yOf(baseAt(i) - (1 - (rg - rd) / rg) * gapAt(i));
        rPts.push(xOf(i).toFixed(1) + "," + lastY.toFixed(1));
      }
    }
    if (rPts.length >= 2) {
      refLines.push({
        key: rs.run + "-" + rIdx,
        points: rPts.join(" "),
        sw: rIdx === 0 ? 1.9 : 1.5,
        dash: rIdx === 0 ? "5 4" : "2 4",
        op: rIdx === 0 ? 0.88 : 0.68
      });
      if (!compact && rIdx === 0 && lastY !== null) {
        callouts.push({ origY: lastY, y: lastY, text: shortRun(rs.label || rs.run).slice(0, 18), tone: "compare" });
      }
    }
  });

  if (!compact) {
    const li = Math.max(0, Math.min(n - 1, nDone - 1));
    const llv = nDone > 1 ? yL(li) : null;
    const ycEnd = yOf(yC(n - 1));
    const ywEnd = yOf(yW(n - 1));
    callouts.push(
      { origY: ycEnd, y: ycEnd, text: "Correct Path", tone: "correct" },
      { origY: ywEnd, y: ywEnd, text: "Wrong Path", tone: "wrong" }
    );
    if (llv !== null) {
      const ylEnd = yOf(llv);
      callouts.push({ origY: ylEnd, y: ylEnd, text: h1 ? "Edited model (H1)" : "Edited model", tone: "live" });
    }
    callouts.sort((a, b) => a.origY - b.origY);
    const minGap = 20;
    const topLim = T + 12;
    const botLim = B - 2;
    for (let i = 0; i < callouts.length; i++) {
      callouts[i].y = Math.max(topLim, Math.min(botLim, callouts[i].y));
      if (i > 0 && callouts[i].y - callouts[i - 1].y < minGap) {
        callouts[i].y = callouts[i - 1].y + minGap;
      }
    }
    if (callouts.length > 0 && callouts[callouts.length - 1].y > botLim) {
      callouts[callouts.length - 1].y = botLim;
      for (let i = callouts.length - 2; i >= 0; i--) {
        if (callouts[i + 1].y - callouts[i].y < minGap) {
          callouts[i].y = Math.max(topLim, callouts[i + 1].y - minGap);
        }
      }
    }
  }

  let maxDw = 0;
  for (let i = 1; i < nDone; i++) {
    const v = Number(dwArr[i] || 0);
    if (v > maxDw) maxDw = v;
  }
  const bw = Math.max(2.4, Math.min(16, W / n - 2));
  const dwBars = [];
  for (let i = 0; i < n; i++) {
    const px = xOf(i);
    if (i === 0) {
      dwBars.push({ i, kind: "lock", cx: px, cy: S_B - 3 });
    } else if (i >= nDone) {
      dwBars.push({ i, kind: "pending", x: px - bw / 2, y: S_B - 2, w: bw, h: 2 });
    } else {
      const bh = Math.max(2, (Number(dwArr[i] || 0) / (maxDw || 1)) * (S_H - 6));
      dwBars.push({ i, kind: accArr[i] ? "edited" : "untouched", x: px - bw / 2, y: S_B - bh, w: bw, h: bh });
    }
  }

  let frontier = null;
  if (nDone > 0) {
    const ci = Math.min(n - 1, nDone - 1);
    const ylv = yL(ci);
    frontier = { idx: ci, cx: xOf(ci), cy: yOf(ylv !== null ? ylv : yW(ci)) };
  }

  return {
    width, height, compact, wide, tf, ef, L, R, W, T, B, H, S_T, S_B, S_H, n, nDone, m,
    xOf, yTicks, xTicks, pts,
    corridorPts: ptsC.concat(ptsW.slice().reverse()).join(" "),
    revWashPts: cTop.length >= 2 ? cTop.concat(cBot).join(" ") : null,
    orthWashPts: (showOrth && oTop.length >= 2) ? oTop.concat(oBot).join(" ") : null,
    cleanWashPts: (showCorrLive && clTop.length >= 2) ? clTop.concat(clBot).join(" ") : null,
    lineC: ptsC.join(" "),
    lineW: ptsW.join(" "),
    lineL: ptsL.length >= 2 ? ptsL.join(" ") : null,
    linePre: (showPre && ptsPre.length >= 2) ? ptsPre.join(" ") : null,
    lineCL: (showCorrLive && ptsCL.length >= 2) ? ptsCL.join(" ") : null,
    refLines,
    callouts,
    maxDw,
    dwBars,
    lock0: { cx: xOf(0), cy: yOf(yC(0)) },
    frontier
  };
}

function inspectBlockAt(path, k, h1, isPinned) {
  const m = path.m || [];
  const n = m.length || 70;
  const idx = Math.max(0, Math.min(n - 1, k));
  const nDone = Number(path.n_done || 0);
  const wArr = h1 ? (path.h1_w || []) : (path.w || []);
  const sqArr = h1 ? (path.h1_sq || []) : (path.sq || []);
  const cdArr = h1 ? (path.h1_cd || []) : (path.cd || []);
  const mat = m[idx] || ("#" + idx);
  const isSolved = idx < nDone && (typeof wArr[idx] === "number" || typeof sqArr[idx] === "number");
  const corrNorm = Number((path.b || [])[idx] !== undefined ? path.b[idx] : 0.5);
  const origDist = Number((path.g || [])[idx] || 0);
  const liveDist = (idx === 0 || isSolved) ? distToCorrectAt(path, idx, h1) : null;
  const orth = (isSolved && !h1 && typeof (path.o || [])[idx] === "number") ? path.o[idx] : null;
  const cd = (isSolved && typeof cdArr[idx] === "number") ? cdArr[idx] : null;
  const c0 = Number(path.control_0a_diff || 0);

  let stateWord = "Pending solve";
  if (idx === 0) stateWord = c0 <= 1e-5 ? "Untouched control" : "Control moved";
  else if (isSolved) stateWord = (path.acc || [])[idx] ? "Edited" : "Solved · untouched";

  let liveText = "Pending", liveSub = "Awaiting causal pass";
  let closedText = "Pending", closedSub = "Not yet solved", closedTone = "neutral";
  if (idx === 0) {
    liveText = fmtNum(c0, 4) + " RMS";
    liveSub = "Prefix lock";
    closedText = c0 <= 1e-5 ? "Exact 0.0" : "Moved";
    closedSub = c0 <= 1e-5 ? "Zero weights touched" : "Expected 0.0000";
    closedTone = c0 <= 1e-5 ? "correct" : "wrong";
  } else if (isSolved && liveDist !== null && origDist > 0) {
    const delta = origDist - liveDist;
    liveText = fmtNum(liveDist, 4) + " RMS";
    liveSub = orth !== null ? ("Off-axis " + fmtNum(orth, 4) + " RMS") : "To Correct Trace";
    closedText = fmtPct((delta / origDist) * 100, true);
    closedSub = Math.abs(delta).toFixed(4) + (delta < 0 ? " RMS farther" : " RMS closer");
    closedTone = delta >= 0 ? "live" : "wrong";
  }

  const barScale = Math.max(origDist, liveDist || 0, 1e-6);
  return {
    idx,
    roleHeading: isPinned ? "Pinned block (Esc to unpin)" : "Inspected block",
    matLabel: mat + " (" + (idx + 1) + " / " + n + ")",
    stateSub: humanRole(mat) + " · " + stateWord,
    corrNormText: fmtNum(corrNorm, 4) + " RMS",
    origDistText: idx === 0 ? "0.0000 RMS" : (fmtNum(origDist, 4) + " RMS"),
    origFrac: idx === 0 ? 0 : Math.max(0, Math.min(1, origDist / barScale)),
    liveText,
    liveSub,
    liveFrac: (idx === 0 || liveDist === null) ? 0 : Math.max(0, Math.min(1, liveDist / barScale)),
    closedText,
    closedSub,
    closedTone,
    dwText: idx === 0 ? "0.000%" : (isSolved ? (fmtNum(Number((path.dw || [])[idx] || 0), 3) + "%") : "—"),
    cleanSub: cd !== null ? ("Clean shift " + fmtNum(cd, 4) + " RMS") : "Clean shift —"
  };
}
"""

_SHARED_FIGURE_CSS = r"""
html, body {
  margin: 0; min-height: 100%; background: var(--ground); color: var(--ink-strong);
  font-family: var(--font-sans); font-variant-numeric: tabular-nums;
}
[hidden] { display: none !important; }
.wp-head { display: grid; gap: var(--step-3); min-width: 0; }
.wp-head-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--gap-hug) var(--step-4); }
.wp-sub { display: flex; flex-wrap: wrap; align-items: center; gap: var(--step-3) var(--step-6); color: var(--ink-quiet); min-width: 0; }
.wp-sub code { padding: var(--step-half) var(--step-2); border-radius: var(--corner-mark); background: var(--terminal-fill); color: var(--ink-strong); overflow-wrap: anywhere; }
.wp-figure-stack { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--step-6); min-width: 0; }
.wp-toolbar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: var(--step-3) var(--gap-text); min-width: 0;
}
.wp-toolbar-group { display: flex; flex-wrap: wrap; align-items: center; gap: var(--step-3) var(--step-5); min-width: 0; max-width: 100%; }
.wp-inline-select {
  display: inline-flex; align-items: center; gap: var(--step-2); min-width: 0;
}
.wp-inline-select select {
  min-height: var(--target); padding: var(--step-2) var(--step-3); border-radius: var(--corner-control);
  border: none; background: var(--terminal-fill); color: var(--ink-strong);
  font: inherit; cursor: pointer; min-width: 13.5rem; max-width: 100%;
}
.wp-figure {
  margin: 0; padding: var(--layout-plot); background: var(--bench-screen); color: var(--bench-light);
  border-radius: var(--corner-surface); display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--step-4); min-width: 0;
}
.wp-legend { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--step-2) var(--step-5); }
.wp-keys { display: flex; flex-wrap: wrap; align-items: center; gap: var(--step-2) var(--step-5); }
.wp-key { display: inline-flex; align-items: center; gap: var(--gap-hug); color: var(--bench-light); }
.wp-key-sub, .wp-figure-note, .wp-loupe-k, .wp-loupe-sub { color: var(--bench-copy); }
.wp-figure-note { margin: 0; }
.wp-swatch { width: var(--step-5); height: 3px; border-radius: var(--corner-fine); flex: none; }
.wp-swatch-correct { background: var(--die-face); }
.wp-swatch-live { background: var(--pig-prussian); height: 4px; }
.wp-swatch-wrong { background: repeating-linear-gradient(90deg, var(--die-alert) 0 6px, transparent 6px 10px); }
.wp-swatch-compare { background: repeating-linear-gradient(90deg, var(--pig-ormolu) 0 5px, transparent 5px 9px); }
.wp-stage { width: 100%; min-width: 0; border-radius: var(--corner-control); }
.wp-stage:focus-visible { outline: var(--ring) solid var(--focus-ring); outline-offset: var(--step-1); }
.wp-svg { display: block; width: 100%; height: auto; touch-action: pan-y; user-select: none; }
.wp-svg text { font-family: var(--font-mono); fill: var(--bench-copy); }
.wp-svg text.wp-callout { font-family: var(--font-sans); font-weight: 600; }
.wp-loupe {
  display: grid; grid-template-columns: minmax(0, 1.35fr) repeat(5, minmax(0, 1fr));
  gap: var(--step-3) var(--step-4); padding-block-start: var(--step-6);
}
.wp-loupe-cell { display: grid; gap: var(--step-1); min-width: 0; }
.wp-loupe-v { color: var(--bench-light); overflow-wrap: anywhere; }
.wp-loupe-v[data-tone="correct"] { color: var(--die-face); }
.wp-loupe-v[data-tone="live"] { color: var(--pig-prussian); }
.wp-loupe-v[data-tone="wrong"] { color: var(--die-alert); }
.wp-table-wrap { overflow-x: auto; margin-block-start: var(--step-3); scrollbar-width: thin; }
.wp-table { width: 100%; border-spacing: 0; text-align: start; font-variant-numeric: tabular-nums; }
.wp-table :is(th, td) { padding: var(--step-4); white-space: nowrap; text-align: start; }
.wp-table tr[data-pinned="true"] td { background: var(--selected-fill); }
.wp-notes { display: grid; gap: var(--step-3); padding-block-start: var(--step-3); }
@media (max-width: 65.625rem) { .wp-loupe { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 32.5rem) {
  .wp-toolbar { padding: var(--step-3); }
  .wp-figure { padding: var(--step-4); }
  .wp-key-sub { display: none; }
  .wp-loupe { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

_WEB_ONLY_CSS = r"""
:root {
    --layout-wide: 100%;
    --frame-max: 100%;
    --layout-measure: clamp(7.5rem, 18vw, 14rem);
    --layout-gutter: clamp(var(--step-5), 3vw, var(--step-16));
}
/* Group by space; keep the kit's focus ring and forced-colour edges. */
@media (forced-colors: none) {
  #root {
    --line: var(--step-none);
    --control-fill: var(--selected-fill);
  }
}
@media (max-width: 23.75rem) {
  #root nav { --step-6: var(--gap-hug); }
}
@media (min-width: 46.875rem) {
  #root { --step-6: var(--gap-heading); }
}
@media (min-width: 118.75rem) {
  #root { --step-6: var(--gap-block); --step-4: var(--step-5); }
}

.wp-stale { color: var(--waiting); }
.wp-head-actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--step-3); }
.wp-summary-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: var(--step-4) var(--gap-block);
  padding-block: var(--gap-text);
  --measure: 100%;
  --plot-fill: var(--info);
  --layout-bars: var(--size-track);
}
.wp-metric-card {
  display: grid;
  grid-row: span 3;
  grid-template-rows: subgrid;
  grid-template-columns: minmax(0, 1fr);
  align-items: end;
  min-width: 0;
  font-variant-numeric: tabular-nums;
}
.wp-reading { display: grid; gap: var(--step-3); align-self: start; }
.wp-reading strong { line-height: var(--leading-tight); }
.wp-metric-card > :last-child { align-self: start; color: var(--ink-quiet); text-wrap: pretty; }
.wp-bars-axis { display: flex; justify-content: space-between; gap: var(--gap-hug); flex-wrap: wrap; }
@media (min-width: 118.75rem) {
  .wp-summary-strip { column-gap: var(--gap-section); padding-block: var(--gap-heading); }
}
@media (max-width: 74.375rem) {
  .wp-summary-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .wp-metric-card:nth-child(n+3) { margin-block-start: var(--step-4); }
}
@media (max-width: 38rem) {
  .wp-summary-strip { grid-template-columns: minmax(0, 1fr); }
  .wp-metric-card + .wp-metric-card { margin-block-start: var(--gap-text); }
  .wp-reading { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; }
}

@media (max-width: 23.75rem) {
  .wp-reading { display: grid; }
  .wp-inline-select { display: grid; width: 100%; }
  .wp-inline-select select { min-width: 0; }
}
.wp-stage-coverage { display: grid; gap: var(--gap-hug); --layout-bars: var(--point); }
.wp-stage-labels { display: grid; grid-template-columns: repeat(4, 1fr); text-align: center; gap: var(--step-1); }
.wp-loupe-cell { grid-template-rows: subgrid; grid-row: span 4; }
.wp-loupe-sub { grid-row: 4; text-wrap: balance; }
.wp-loupe { row-gap: var(--step-3); }
@media (min-width: 38rem) {
  .wp-loupe-cell .wp-loupe-v { white-space: nowrap; }
}
.wp-head h1 { text-wrap: balance; }
.wp-loupe-bar { height: 5px; border-radius: var(--corner-round); background: var(--die-free); overflow: hidden; }
.wp-loupe-bar i { display: block; height: 100%; border-radius: var(--corner-round); }
.wp-wide-grid { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--step-6); align-items: start; min-width: 0; }
.wp-side-stack { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--step-6); min-width: 0; }
@media (min-width: 118.75rem) {
  .wp-figure-stack :is(.t-datum,.t-output,.t-label) { font-size: var(--type-body); }
  .wp-wide-grid { grid-template-columns: minmax(0, 1.62fr) minmax(0, 1fr); gap: var(--gap-section); }
}
@media (max-width: 68rem) { .wp-summary-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 32.5rem) { .wp-summary-strip { grid-template-columns: minmax(0, 1fr); } }
.wp-table th:first-child, .wp-table td:first-child {
  position: sticky; inset-inline-start: 0; background: var(--ground);
}
.wp-block-pick {
  border: 0; background: none; color: var(--ink-strong); font: inherit;
  padding: var(--step-1) 0; min-height: var(--target); cursor: pointer; text-align: start;
}
.wp-block-pick:hover { text-decoration: underline; text-underline-offset: var(--underline); }
.wp-conditions {
  margin: 0; padding-inline-start: var(--step-5); display: grid;
  gap: var(--step-1); color: var(--ink-quiet); max-width: var(--measure-read);
}
"""

# ============================================================================
# Torad web workspace
# Loads /torad-kit/tokens.css, /torad-kit/components/bundle.css,
# /torad-kit/react-globals.js, /torad-kit/components/bundle.js and mounts real
# window.Torad components.
# ============================================================================
_WEB_APP_TEMPLATE = r"""<!doctype html>
<html lang="en" data-theme="day">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Trace paths · Torad Labs</title>
__TORAD_HEAD_INCLUDES__
<style>
__SHARED_FIGURE_CSS__
__WEB_ONLY_CSS__
</style>
</head>
<body>
<div id="root"></div>
<script>
(() => {
  "use strict";
  const FALLBACK_NAME = "Trace paths";
  const POLL_MS = __SAFE_POLL__;
  const HTTP_POLL_URL = "/api/snap";
  const INITIAL = __SAFE_JSON__;

  __SHARED_CORE_JS__

  applyThemeAttr(readInitialTheme());

  const R = window.React;
  const ReactDOM = window.ReactDOM;
  const T = window.Torad;
  const h = R.createElement;

  const THEME_LABELS = { day: "Day", night: "Night", temple: "Temple" };
  const LABEL_TO_THEME = { Day: "day", Night: "night", Temple: "temple" };
  const CALLOUT_COLORS = {
    correct: "var(--die-face)",
    live: "var(--pig-prussian)",
    wrong: "var(--die-alert)",
    compare: "var(--pig-ormolu)"
  };

  function TraceWorkspace() {
    const [theme, setTheme] = R.useState(readInitialTheme);
    const [liveSnap, setLiveSnap] = R.useState(INITIAL);
    const [paused, setPaused] = R.useState(false);
    const [gotUpdate, setGotUpdate] = R.useState(false);
    const [httpFailures, setHttpFailures] = R.useState(0);
    const [lastUpdatedMs, setLastUpdatedMs] = R.useState(() => Date.now());
    const [nowMs, setNowMs] = R.useState(() => Date.now());
    const [activeDataset, setActiveDataset] = R.useState("live");
    const [showH1, setShowH1] = R.useState(false);
    const [showBench, setShowBench] = R.useState(true);
    const [showCorrLive, setShowCorrLive] = R.useState(false);
    const [showPre, setShowPre] = R.useState(false);
    const [showOrth, setShowOrth] = R.useState(false);
    const [hoverIdx, setHoverIdx] = R.useState(null);
    const [pinnedIdx, setPinnedIdx] = R.useState(null);

    const stageRef = R.useRef(null);
    const comparisonRef = R.useRef(null);
    const pausedRef = R.useRef(paused);
    pausedRef.current = paused;
    const [dims, setDims] = R.useState(() => ({
      cw: Math.min(1180, Math.max(300, (window.innerWidth || 1280) - 96)),
      vh: window.innerHeight || 900
    }));

    R.useEffect(() => { applyThemeAttr(theme); }, [theme]);

    R.useEffect(() => {
      const id = setInterval(() => setNowMs(Date.now()), 1000);
      return () => clearInterval(id);
    }, []);

    R.useLayoutEffect(() => {
      const node = stageRef.current;
      if (!node) return;
      const measure = () => {
        const w = node.clientWidth;
        const side = comparisonRef.current;
        const row = node.closest(".wp-wide-grid");
        const figure = node.closest("figure");
        const fitHeight = side && figure && row && window.matchMedia("(min-width: 118.75rem)").matches
          ? Math.max(430, Math.round(side.offsetHeight - (figure.getBoundingClientRect().bottom - row.getBoundingClientRect().top - node.offsetHeight)))
          : null;
        if (w > 0) setDims({ cw: w, vh: window.innerHeight || 900, fitHeight });
      };
      measure();
      if (typeof ResizeObserver === "function") {
        let raf = 0;
        const ro = new ResizeObserver(() => {
          if (raf) cancelAnimationFrame(raf);
          raf = requestAnimationFrame(() => { raf = 0; measure(); });
        });
        ro.observe(node);
        ro.observe(comparisonRef.current);
        return () => { if (raf) cancelAnimationFrame(raf); ro.disconnect(); };
      }
      window.addEventListener("resize", measure);
      return () => window.removeEventListener("resize", measure);
    }, []);

    R.useEffect(() => {
      const accept = (data, tsMs) => {
        if (pausedRef.current || !data || typeof data !== "object" || !data.path) return;
        setLiveSnap((prev) => {
          if (prev && data.run && prev.run && data.run !== prev.run) {
            setActiveDataset("live");
            setPinnedIdx(null);
          }
          return data;
        });
        setGotUpdate(true);
        setHttpFailures(0);
        setLastUpdatedMs(tsMs || Date.now());
      };

      let alive = true;
      const pollHttp = async () => {
        if (pausedRef.current || !alive) return;
        try {
          const r = await fetch(HTTP_POLL_URL, { cache: "no-store" });
          if (!r.ok) { if (alive) setHttpFailures((c) => c + 1); return; }
          const data = await r.json();
          if (alive) accept(data, Date.now());
        } catch (_e) {
          if (alive) setHttpFailures((c) => c + 1);
        }
      };
      pollHttp();
      const timer = setInterval(pollHttp, POLL_MS);
      return () => { alive = false; clearInterval(timer); };
    }, []);

    const refs = Array.isArray(liveSnap && liveSnap.refs) ? liveSnap.refs : [];
    let isRef = false, activeRef = null, path = (liveSnap && liveSnap.path) || {};
    if (activeDataset.startsWith("ref:")) {
      const rIdx = Number(activeDataset.slice(4));
      if (refs[rIdx] && refs[rIdx].path) {
        isRef = true;
        activeRef = refs[rIdx];
        path = refs[rIdx].path;
      }
    }
    const ms = isRef ? activeRef : (liveSnap || {});
    const m = path.m || [];
    const n = m.length || 70;
    const nDone = Number(path.n_done || 0);
    const hasH1 = Array.isArray(path.h1_w) && path.h1_w.length === n;
    const h1 = showH1 && hasH1;

    const slug = isRef ? (activeRef.run || activeRef.label) : ((liveSnap && liveSnap.run) || FALLBACK_NAME);
    const activeTitle = (isRef && activeRef.label) ? activeRef.label : humanRun(slug);
    const st = String(ms.status || (ms.done ? "complete" : "running")).toLowerCase();
    const isDone = Boolean(ms.done) || st === "complete";
    const cp = Number(ms.current_pass || 1);
    const c0 = Number(path.control_0a_diff || 0);
    const hasBreach = c0 > 1e-5;

    let statusTone = "info", statusWorking = false, statusWord = "Complete";
    if (st === "failed") { statusTone = "danger"; statusWord = "Failed"; }
    else if (hasBreach) { statusTone = "danger"; statusWord = "Control 0a moved"; }
    else if (paused) { statusTone = "waiting"; statusWord = "Paused"; }
    else if (st === "queued") { statusTone = "waiting"; statusWord = "Queued"; }
    else if (!isDone && !isRef) {
      statusTone = "live";
      statusWorking = true;
      statusWord = st === "replaying"
        ? ("Streaming " + nDone + " / " + n)
        : (cp > 0 ? ("Live · Pass " + cp) : "Live · Baseline");
    } else if (isRef) {
      statusTone = "info";
      statusWord = "Saved reference";
    }

    const ageSec = Math.max(0, Math.round((nowMs - lastUpdatedMs) / 1000));
    const tsPrefix = (liveSnap && liveSnap.ts) ? (liveSnap.ts + " CT · ") : "";
    const freshText = isDone ? "Archived measurement" : httpFailures >= 3
      ? (tsPrefix + "Feed unreachable · retrying")
      : paused
        ? (tsPrefix + "Stream paused")
        : gotUpdate
          ? (tsPrefix + (ageSec < 2 ? "updated just now" : ("updated " + ageSec + "s ago")))
          : (tsPrefix + "snapshot " + ageSec + "s ago");

    const sum = pathSummary(path, h1);
    const activeRefs = showBench
      ? refs.filter((r) => r && r.path && Number(r.path.n_done || 0) >= 2 && (!isRef || r.run !== activeRef.run))
      : [];

    const edited = (path.acc || []).slice(0, nDone).reduce((a, b) => a + (b ? 1 : 0), 0);
    const medCd = Number((h1 ? path.h1_median_corr_drift : path.median_corr_drift) || 0);
    const rs = (liveSnap && liveSnap.result_summary) || null;
    const stopNote = (!isRef && rs && rs.stop_reason) ? humanStop(rs.stop_reason) : "";

    const runStatusText = (isDone || isRef)
      ? (stopNote || ("Completed " + nDone + " of " + n + " causal blocks"))
      : paused
        ? ("Paused at " + nDone + " of " + n + " causal blocks")
        : (humanPhase(ms.phase, st) + " · " + nDone + " / " + n + " blocks" + (path.current_matrix ? (" · now " + path.current_matrix) : ""));

    const geom = computeFigureGeometry({
      path, activeRefs, h1, showCorrLive, showPre, showOrth, ...dims
    });

    const focusIdx = pinnedIdx !== null
      ? Math.max(0, Math.min(n - 1, pinnedIdx))
      : (hoverIdx !== null ? Math.max(0, Math.min(n - 1, hoverIdx)) : null);
    const inspectedIdx = focusIdx !== null ? focusIdx : Math.max(0, nDone - 1);
    const loupe = inspectBlockAt(path, inspectedIdx, h1, pinnedIdx !== null);

    const liveShort = shortRun((liveSnap && liveSnap.run) || FALLBACK_NAME);
    const sourceEntries = [{ id: "live", label: (liveSnap.done ? "Archive · " : "Live · ") + liveShort }];
    refs.forEach((r, idx) => {
      const base = "Ref · " + shortRun(r.label || r.run);
      const label = sourceEntries.some((x) => x.label === base) ? (base + " (" + (idx + 1) + ")") : base;
      sourceEntries.push({ id: "ref:" + idx, label });
    });
    const currentSourceLabel = (sourceEntries.find((x) => x.id === activeDataset) || sourceEntries[0]).label;

    // Build Model & Reference Compare columns in shared RMS units
    const livePath = (liveSnap && liveSnap.path) || {};
    const liveH0 = pathSummary(livePath, false);
    const liveN = Number(livePath.n_done || 0);
    const liveEdited = (livePath.acc || []).slice(0, liveN).reduce((a, b) => a + (b ? 1 : 0), 0);
    const liveC0 = Number(livePath.control_0a_diff || 0);
    const liveCd = Number(livePath.median_corr_drift || 0);
    const liveColName = Array.isArray(livePath.h1_w) ? (liveShort + " (Half 0)") : liveShort;

    const compareModels = [
      {
        id: "stock",
        col: "Original Wrong",
        dist: liveH0.rmsOrig > 0 ? (liveH0.rmsOrig.toFixed(4) + " RMS") : "—",
        distFrac: liveH0.rmsOrig > 0 ? 1 : 0,
        distTone: "danger",
        closed: "0.0%",
        closedFrac: 0,
        closedTone: "danger",
        editShare: 0, shift: 0,
        blocks: "0 / " + n + " edited",
        c0Text: "0.0000 RMS",
        c0Tone: "live",
        clean: "0.0000 RMS"
      },
      {
        id: "live:h0",
        col: liveColName,
        dist: liveH0.count > 0 ? (liveH0.rmsLive.toFixed(4) + " RMS") : "Pending",
        distFrac: (liveH0.count > 0 && liveH0.rmsOrig > 0) ? Math.min(1, liveH0.rmsLive / liveH0.rmsOrig) : 0,
        distTone: liveH0.closedFrac > 0 ? "live" : "waiting",
        closed: liveH0.count > 0 ? fmtPct(liveH0.closedFrac * 100, true) : "0.0%",
        closedFrac: liveH0.count > 0 ? Math.max(0, Math.min(1, liveH0.closedFrac)) : 0,
        closedTone: liveH0.closedFrac > 0 ? "live" : "waiting",
        blocks: liveEdited + " / " + liveN + " edited",
        c0Text: liveC0.toFixed(4) + " RMS",
        c0Tone: liveC0 <= 1e-5 ? "live" : "danger",
        editShare: liveEdited / (liveN || 1), shift: liveN > 1 ? liveCd : 0,
        clean: liveN > 1 ? (fmtNum(liveCd, 4) + " RMS") : "—"
      }
    ];

    if (Array.isArray(livePath.h1_w) && livePath.h1_w.length === (livePath.m || []).length) {
      const liveH1 = pathSummary(livePath, true);
      const h1Cd = Number(livePath.h1_median_corr_drift || 0);
      compareModels.push({
        id: "live:h1",
        col: liveShort + " (Half 1)",
        dist: liveH1.count > 0 ? (liveH1.rmsLive.toFixed(4) + " RMS") : "Pending",
        distFrac: (liveH1.count > 0 && liveH1.rmsOrig > 0) ? Math.min(1, liveH1.rmsLive / liveH1.rmsOrig) : 0,
        distTone: liveH1.closedFrac > 0 ? "live" : "waiting",
        closed: liveH1.count > 0 ? fmtPct(liveH1.closedFrac * 100, true) : "0.0%",
        closedFrac: liveH1.count > 0 ? Math.max(0, Math.min(1, liveH1.closedFrac)) : 0,
        closedTone: liveH1.closedFrac > 0 ? "live" : "waiting",
        blocks: liveEdited + " / " + liveN + " edited",
        c0Text: liveC0.toFixed(4) + " RMS",
        c0Tone: liveC0 <= 1e-5 ? "live" : "danger",
        editShare: liveEdited / (liveN || 1), shift: liveN > 1 ? h1Cd : 0,
          clean: liveN > 1 ? (fmtNum(h1Cd, 4) + " RMS") : "—"
      });
    }

    refs.forEach((r, idx) => {
      if (!r || !r.path) return;
      const rSum = pathSummary(r.path, false);
      const rN = Number(r.path.n_done || 0);
      const rEd = (r.path.acc || []).slice(0, rN).reduce((a, b) => a + (b ? 1 : 0), 0);
      const rC0 = Number(r.path.control_0a_diff || 0);
      const rCd = Number(r.path.median_corr_drift || 0);
      const rawName = shortRun(r.label || r.run);
      const colName = compareModels.some((x) => x.col === rawName) ? (rawName + " (" + (idx + 1) + ")") : rawName;
      compareModels.push({
        id: "ref:" + idx,
        col: colName,
        dist: rSum.count > 0 ? (rSum.rmsLive.toFixed(4) + " RMS") : "Pending",
        distFrac: (rSum.count > 0 && liveH0.rmsOrig > 0) ? Math.min(1, rSum.rmsLive / liveH0.rmsOrig) : (rSum.count > 0 && rSum.rmsOrig > 0 ? Math.min(1, rSum.rmsLive / rSum.rmsOrig) : 0),
        distTone: rSum.closedFrac > 0 ? "info" : "waiting",
        closed: rSum.count > 0 ? fmtPct(rSum.closedFrac * 100, true) : "0.0%",
        closedFrac: rSum.count > 0 ? Math.max(0, Math.min(1, rSum.closedFrac)) : 0,
        closedTone: rSum.closedFrac > 0 ? "info" : "waiting",
        blocks: rEd + " / " + rN + " edited",
        c0Text: rC0.toFixed(4) + " RMS",
        c0Tone: rC0 <= 1e-5 ? "live" : "danger",
        editShare: rEd / (rN || 1), shift: rN > 1 ? rCd : 0,
        clean: rN > 1 ? (fmtNum(rCd, 4) + " RMS") : "—"
      });
    });

    const activeCompareCol = isRef
      ? ((compareModels.find((x) => x.id === activeDataset) || compareModels[1]).col)
      : (h1 && compareModels.some((x) => x.id === "live:h1")
          ? (compareModels.find((x) => x.id === "live:h1").col)
          : compareModels[1].col);

    const onSelectCompareCol = (col) => {
      const hit = compareModels.find((x) => x.col === col);
      if (!hit || hit.id === "stock") return;
      if (hit.id === "live:h0") { setActiveDataset("live"); setShowH1(false); }
      else if (hit.id === "live:h1") { setActiveDataset("live"); setShowH1(true); }
      else if (hit.id.startsWith("ref:")) { setActiveDataset(hit.id); setShowH1(false); }
    };

    const relativeShifts = (shifts) => {
      const peak = Math.max(0, ...shifts);
      return shifts.map(x => peak ? x / peak : 0);
    };
    const compareTable = h(T.Compare, {
      label: "Computational trace models",
      columns: compareModels.map((x) => x.col),
      value: activeCompareCol,
      onChange: onSelectCompareCol,
      rows: [
        { label: "Distance to correct", values: compareModels.map((x) => x.dist), fractions: compareModels.map((x) => x.distFrac), tones: compareModels.map((x) => x.distTone) },
        { label: "Linear distance closed", values: compareModels.map((x) => x.closed), fractions: compareModels.map((x) => x.closedFrac), tones: compareModels.map((x) => x.closedTone) },
        { label: "Edited causal blocks", values: compareModels.map((x) => x.blocks), fractions: compareModels.map(x => x.editShare) },
        { label: "Untouched prefix (0a)", values: compareModels.map((x) => x.c0Text), tones: compareModels.map((x) => x.c0Tone) },
        { label: "Clean shift (read-only)", values: compareModels.map((x) => x.clean), fractions: relativeShifts(compareModels.map(x => x.shift)) }
      ]
    });

    const passHist = Array.isArray(liveSnap && liveSnap.pass_history) ? liveSnap.pass_history : [];
    const bestPass = Number((rs && rs.selected_pass) || (liveSnap && liveSnap.best_pass) || 0);
    let passCompareSection = null;
    if (passHist.length > 0) {
      const passEntries = passHist.map((p, idx) => {
        const pIdx = Number(p.pass_idx || (idx + 1));
        const isBest = bestPass > 0 && pIdx === bestPass;
        const sq = typeof p.closed_pct === "number" ? p.closed_pct : null;
        const lin = sq !== null
          ? (1 - Math.sqrt(Math.max(0, 1 - sq / 100))) * 100
          : (typeof p.along === "number" ? p.along * 100 : 0);
        const pc0 = typeof p.c0a === "number" ? p.c0a : 0;
        const baseName = isBest ? ("Pass " + pIdx + (isDone ? " (selected)" : " (best so far)")) : ("Pass " + pIdx);
        return { pIdx, col: baseName, lin, sq, along: p.along, written: p.written, pc0, rightRms: p.right_rms };
      });
      const defaultPassCol = (passEntries.find((x) => x.pIdx === bestPass) || passEntries[passEntries.length - 1]).col;
      passCompareSection = h(T.Section, {
        kind: "compare",
        asks: "How did distance to the spotless correct trace progress across causal passes?",
        title: "Completed passes · active error"
      }, h(T.Compare, {
        label: "Causal pass history",
        columns: passEntries.map((x) => x.col),
        defaultValue: defaultPassCol,
        rows: [
          {
            label: "Active distance closed",
            values: passEntries.map((x) => fmtPct(x.lin, true)),
            fractions: passEntries.map((x) => Math.max(0, Math.min(1, x.lin / 100)))
          },
          {
            label: "Squared gap closed",
            values: passEntries.map((x) => x.sq !== null ? fmtPct(x.sq, true) : "—"),
            fractions: passEntries.map((x) => x.sq !== null ? Math.max(0, Math.min(1, x.sq / 100)) : 0)
          },
          { label: "Directional projection", fractions: passEntries.map(x => Math.min(1, Math.abs(x.along || 0))), values: passEntries.map((x) => fmtNum(x.along, 4)) },
          { label: "Edited blocks", values: passEntries.map((x) => x.written !== undefined ? (x.written + " / " + n) : "—"), fractions: passEntries.map(x => (x.written || 0) / n) },
          {
            label: "Untouched prefix (0a)",
            values: passEntries.map((x) => fmtNum(x.pc0, 4) + " RMS"),
            tones: passEntries.map((x) => x.pc0 <= 1e-5 ? "live" : "danger")
          },
          { label: "Clean shift (read-only)", values: passEntries.map((x) => fmtNum(x.rightRms, 4) + " RMS"), fractions: relativeShifts(passEntries.map(x => x.rightRms || 0)) }
        ]
      }));
    }

    const idxFromClientX = (rect, clientX) => {
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(rect.width, 1)));
      return Math.round(frac * (n - 1));
    };

    const onStageKeyDown = (ev) => {
      const cur = inspectedIdx;
      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
        ev.preventDefault();
        const step = (ev.key === "ArrowRight" ? 1 : -1) * (ev.shiftKey ? 5 : 1);
        const next = Math.max(0, Math.min(n - 1, cur + step));
        setPinnedIdx(next);
        setHoverIdx(next);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        setPinnedIdx(0);
        setHoverIdx(0);
      } else if (ev.key === "End") {
        ev.preventDefault();
        const end = Math.max(0, Math.min(n - 1, nDone > 0 ? nDone - 1 : n - 1));
        setPinnedIdx(end);
        setHoverIdx(end);
      } else if (ev.key === "Escape" && pinnedIdx !== null) {
        ev.preventDefault();
        setPinnedIdx(null);
        setHoverIdx(null);
      }
    };

    const themeChoice = h(T.Choice, {
      label: "Theme", options: ["Day", "Night", "Temple"],
      value: THEME_LABELS[theme] || "Day",
      onChange: lbl => setTheme(LABEL_TO_THEME[lbl] || "day")
    });
    const phone = dims.cw < 480;
    const bar = h(T.Bar, {
      home: window.Workspaces.home,
      current: "3-trace",
      links: window.Workspaces.links,
      tools: phone ? null : themeChoice
    });

    const gpu = ms.gpu0;
    const stayWord = ms.localized_stay_terms === false ? "Unbraked target" : "Stay-anchored";
    const donorWord = ms.localized_unshrunk_donor ? "Unshrunk donor" : "Shrunk donor";
    const logTail = (!isRef && Array.isArray(liveSnap && liveSnap.log_tail)) ? liveSnap.log_tail : [];
    const dwSpark = [];
    for (let i = 1; i < n; i += 3) {
      dwSpark.push(Math.max(0, ...(path.dw || []).slice(i, Math.min(i + 3, nDone))));
    }
    const causalSteps = buildCausalSteps(nDone, n);
    const reading = (value, label) => h("div", { className: "wp-reading" },
      h("span", { className: "t-title" }, label),
      h("strong", { className: "t-section" }, value));
    const stages = causalSteps.map((cs, i) => {
      const start = i ? causalSteps[i - 1].end : 0;
      const count = Math.max(0, Math.min(nDone, cs.end) - start);
      return { label: cs.name.split(" ")[0], count, total: cs.end - start };
    });
    const closedPctVal = sum.count > 0 ? Math.max(0, Math.min(100, sum.closedFrac * 100)) : 0;

    if (!nDone && st === "queued") return h(T.Page, { kind: "workspace", bar },
      h("h1", { className: "t-page" }, activeTitle),
      h(T.EmptyState, { title: "No path measurements yet" },
        "Choose a run with identical-tokens-evaluation.json, live-progress.json or build.jsonl."));
    return h(T.Page, { kind: "workspace", bar },
      h("header", { className: "wp-head" },
        h("div", { className: "wp-head-top" },
          h("h1", { className: "t-page" }, activeTitle),
          h("div", { className: "wp-head-actions" },
            h(T.Status, { tone: statusTone, working: statusWorking }, statusWord),
            !isRef && !isDone && h(T.Button, {
              tone: "primary",
              onClick: () => setPaused((p) => !p)
            }, h(T.Icon, { name: paused ? "play" : "pause" }), paused ? "Resume stream" : "Pause stream")
          )
        ),
        h("p", { className: "t-meta wp-sub" },
          h("span", { className: httpFailures >= 3 ? "wp-stale" : undefined }, freshText),
          !isRef && passHist.length > 0 && ms.current_pass > 0 &&
            h("span", { className: "t-title" }, "Showing pass " + cp +
              (bestPass && isDone ? " · checkpoint " + bestPass : "")),
          h("span", null, runStatusText),
          gpu && h("span", { className: "t-code" }, "GPU 0 · " + gpu.util_pct + "% · " + gpu.mem_used_mib + " MiB")
        )
      ),

      hasBreach && st !== "failed" && h(T.Notice, {
        tone: "danger",
        title: "Prefix control 0a moved"
      }, "Unedited prefix block 0a shifted by " + c0.toFixed(6) + " RMS (expected 0.000000)."),

      st === "failed" && h(T.Notice, {
        tone: "danger",
        title: "Run failed"
      }, humanPhase(ms.phase, "failed") + " · Stopped at " + nDone + " of " + n + " causal blocks (" + (path.current_matrix || "0a") + ")."),

      h("section", { className: "wp-summary-strip", "aria-label": "Trace convergence summary" },
        h("div", { className: "wp-metric-card" },
          reading(nDone + " / " + n, "Causal blocks processed"),
          h(T.Meter, { label: "Edited", value: edited, max: n }),
          h("span", { className: "t-body" }, nDone > 1 ? "Median shift " + fmtNum(ms.median_dw_pct, 3) + "%" : humanPhase(ms.phase, st))
        ),
        h("div", { className: "wp-metric-card" },
          reading((sum.count > 0 ? sum.rmsLive : sum.rmsOrig).toFixed(4),
            (h1 ? "Half 1" : "Trace distance") + " · RMS"),
          h(T.Meter, {
            label: "Linear closure (%)",
            value: Math.round(closedPctVal * 10) / 10,
            max: 100
          }),
          h("span", { className: "t-body" }, sum.count > 0
            ? ("Start " + sum.rmsOrig.toFixed(4) + " RMS · " + sum.count + " blocks")
            : "Unedited wrong-to-correct RMS distance")
        ),
        h("div", { className: "wp-metric-card" },
          reading(geom.maxDw.toFixed(3) + "%", "Peak weight shift"),
          h(T.Bars, { label: "Weight shift profile", values: dwSpark, max: geom.maxDw || 1 }),
          h("div", { className: "wp-bars-axis t-output" }, h("span", null, "0f"), h("span", null, "Peaks per 3 blocks"), h("span", null, "34f"))
        ),
        h("div", { className: "wp-metric-card" },
          reading(c0.toFixed(4), (hasBreach ? "Prefix moved" : "Untouched prefix") + " · 0a RMS"),
          h("div", { className: "wp-stage-coverage" },
            h("div", { className: "wp-stage-labels t-output" },
              stages.map(s => h("span", { key: s.label }, s.count + "/" + s.total))),
            h(T.Bars, { label: "Blocks processed by range", values: stages.map(s => s.count / s.total), max: 1 })),
          h("div", { className: "wp-stage-labels t-output" },
            stages.map(s => h("span", { key: s.label }, s.label)))
        )
      ),
      phone && themeChoice,

      h("div", { className: "wp-wide-grid" },
      h(T.Section, {
        kind: "figure",
        asks: "Wrong-to-correct computational curve across blocks 0a–34f",
        title: "Trace trajectory by block"
      },
        h("div", { className: "wp-figure-stack" },
          h("div", { className: "wp-toolbar", role: "region", "aria-label": "Figure settings" },
            h("div", { className: "wp-toolbar-group" },
              sourceEntries.length > 1 && h("label", { className: "wp-inline-select t-body" },
                h("span", { className: "t-title" }, "Source"),
                h("select", {
                  "aria-label": "Trace source",
                  value: currentSourceLabel,
                  onChange: (ev) => {
                    const found = sourceEntries.find((x) => x.label === ev.target.value);
                    if (found) setActiveDataset(found.id);
                  }
                }, sourceEntries.map((x) => h("option", { key: x.id, value: x.label }, x.label)))
              ),
              hasH1 && h(T.Choice, {
                label: "Cohort split",
                options: ["Half 0 · Fit", "Half 1 · Unseen"],
                value: h1 ? "Half 1 · Unseen" : "Half 0 · Fit",
                onChange: (v) => setShowH1(v === "Half 1 · Unseen")
              }),
              refs.length > 0 && h(T.Toggle, {
                label: "References",
                checked: showBench,
                onChange: setShowBench
              }),
              h(T.Toggle, {
                label: "Clean echo",
                checked: showCorrLive,
                onChange: setShowCorrLive
              }),
              h(T.Toggle, {
                label: "Upstream carry",
                checked: showPre,
                onChange: setShowPre
              }),
              h(T.Toggle, {
                label: "Off-axis band",
                checked: showOrth,
                onChange: setShowOrth
              })
            ),
            h("div", { className: "wp-toolbar-group" },
              h(T.IconButton, {
                label: "Inspect previous block",
                name: "prev",
                disabled: inspectedIdx <= 0,
                onClick: () => {
                  const next = Math.max(0, inspectedIdx - 1);
                  setPinnedIdx(next);
                  setHoverIdx(next);
                }
              }),
              h(T.IconButton, {
                label: "Inspect next block",
                name: "next",
                disabled: inspectedIdx >= n - 1,
                onClick: () => {
                  const next = Math.min(n - 1, inspectedIdx + 1);
                  setPinnedIdx(next);
                  setHoverIdx(next);
                }
              }),
              pinnedIdx !== null && h(T.Button, {
                tone: "quiet",
                onClick: () => { setPinnedIdx(null); setHoverIdx(null); }
              }, "Unpin " + (m[pinnedIdx] || "block"))
            )
          ),

          h("figure", { className: "wp-figure", "data-theme": "temple" },
            h("figcaption", { className: "wp-legend" },
              h("div", { className: "wp-keys" },
                h("span", { className: "wp-key t-instrument" },
                  h("span", { className: "wp-swatch wp-swatch-correct", "aria-hidden": true }),
                  "Correct Path "
                ),
                h("span", { className: "wp-key t-instrument" },
                  h("span", { className: "wp-swatch wp-swatch-live", "aria-hidden": true }),
                  "Edited model ",
                  h1 && h("span", { className: "wp-key-sub t-meta" }, "· Unseen half")
                ),
                h("span", { className: "wp-key t-instrument" },
                  h("span", { className: "wp-swatch wp-swatch-wrong", "aria-hidden": true }),
                  "Wrong Path "
                ),
                (activeRefs.length > 0 || showCorrLive) && h("span", { className: "wp-key t-instrument" },
                  h("span", { className: "wp-swatch wp-swatch-compare", "aria-hidden": true }),
                  activeRefs.length === 1 ? shortRun(activeRefs[0].label || activeRefs[0].run) : (activeRefs.length > 1 ? (activeRefs.length + " references") : "Clean echo")
                )
              ),
              h("span", { className: "t-code wp-key-sub" }, "Click or Arrow keys to scrub blocks")
            ),

            nDone <= 1 && st !== "failed" && h("p", { className: "t-meta wp-figure-note" },
              humanPhase(ms.phase, st) + " — Spotless Correct curve shown; Edited model draws block-by-block."
            ),

            h("div", {
              ref: stageRef,
              className: "wp-stage",
              tabIndex: 0,
              role: "group",
              "aria-label": "Interactive 70-block un-normalized curved 3-trace trajectory. Use Left and Right arrow keys to scrub blocks 0a through 34f.",
              onKeyDown: onStageKeyDown
            },
              h("svg", {
                className: "wp-svg",
                viewBox: "0 0 " + geom.width + " " + geom.height,
                role: "img",
                "aria-label": "Un-normalized curved 3-trace computational trajectory across 70 causal blocks: Correct Path, Edited model, and Wrong Path."
              },
                h("g", null,
                  h("text", { x: geom.L, y: geom.T - 9, fontSize: geom.tf }, "Turn magnitude (RMS)"),
                  !geom.compact && geom.n >= 70 && [[2, 38, "1a–19a early relay"], [58, 69, "29a–34f decision"]].map(([i0, i1, lbl]) => {
                    const x0 = geom.xOf(i0), x1 = geom.xOf(i1);
                    return h("g", { key: lbl },
                      h("rect", { x: x0.toFixed(1), y: geom.T, width: Math.max(2, x1 - x0).toFixed(1), height: geom.H, fill: "var(--die-free)", opacity: 0.42 }),
                      h("text", { x: ((x0 + x1) / 2).toFixed(1), y: geom.T + 16, fontSize: geom.tf, textAnchor: "middle" }, lbl)
                    );
                  }),
                  geom.yTicks.map((t) => h("g", { key: t.label },
                    h("line", { x1: geom.L, y1: t.py.toFixed(1), x2: geom.R, y2: t.py.toFixed(1), stroke: "var(--die-line)", strokeWidth: 1 }),
                    h("text", { x: geom.L - 8, y: (t.py + 4).toFixed(1), fontSize: geom.tf, textAnchor: "end" }, t.label)
                  )),
                  h("line", { x1: geom.L, y1: geom.B, x2: geom.R, y2: geom.B, stroke: "var(--die-edge)", strokeWidth: 1 }),
                  geom.xTicks.map((i) => {
                    const px = geom.xOf(i).toFixed(1);
                    return h("g", { key: "x-" + i },
                      h("line", { x1: px, y1: geom.T, x2: px, y2: geom.B, stroke: "var(--die-line)", strokeWidth: 1, opacity: 0.7 }),
                      h("text", {
                        x: px,
                        y: geom.B + 18,
                        fontSize: geom.tf,
                        textAnchor: "middle",
                        style: i === 0 ? { fill: "var(--die-face)" } : undefined
                      }, geom.m[i] || String(i))
                    );
                  })
                ),

                h("g", null,
                  h("polygon", { points: geom.corridorPts, fill: "var(--die-free)", opacity: 0.52 }),
                  geom.revWashPts && h("polygon", { points: geom.revWashPts, fill: "var(--pig-prussian)", opacity: 0.16 }),
                  geom.orthWashPts && h("polygon", { points: geom.orthWashPts, fill: "var(--pig-prussian)", opacity: 0.12 }),
                  geom.cleanWashPts && h("polygon", { points: geom.cleanWashPts, fill: "var(--pig-ormolu)", opacity: 0.14 })
                ),

                h("g", null,
                  geom.refLines.map((rl) => h("polyline", {
                    key: rl.key,
                    points: rl.points,
                    fill: "none",
                    stroke: "var(--pig-ormolu)",
                    strokeWidth: rl.sw,
                    strokeDasharray: rl.dash,
                    opacity: rl.op,
                    strokeLinecap: "round",
                    strokeLinejoin: "round"
                  })),
                  h("polyline", {
                    points: geom.lineW,
                    fill: "none",
                    stroke: "var(--die-alert)",
                    strokeWidth: 2.1,
                    strokeDasharray: "7 5",
                    strokeLinecap: "round",
                    strokeLinejoin: "round"
                  }),
                  h("polyline", {
                    points: geom.lineC,
                    fill: "none",
                    stroke: "var(--die-face)",
                    strokeWidth: 2.5,
                    strokeLinecap: "round",
                    strokeLinejoin: "round"
                  }),
                  geom.linePre && h("polyline", {
                    points: geom.linePre,
                    fill: "none",
                    stroke: "var(--bench-copy)",
                    strokeWidth: 1.5,
                    strokeDasharray: "2 4",
                    strokeLinecap: "round",
                    strokeLinejoin: "round"
                  }),
                  geom.lineCL && h("polyline", {
                    points: geom.lineCL,
                    fill: "none",
                    stroke: "var(--pig-ormolu)",
                    strokeWidth: 1.8,
                    strokeDasharray: "3 3",
                    strokeLinecap: "round",
                    strokeLinejoin: "round"
                  }),
                  geom.lineL && h("polyline", {
                    points: geom.lineL,
                    fill: "none",
                    stroke: "var(--pig-prussian)",
                    strokeWidth: 6,
                    opacity: 0.2,
                    strokeLinecap: "round",
                    strokeLinejoin: "round"
                  }),
                  geom.lineL && h("polyline", {
                    points: geom.lineL,
                    fill: "none",
                    stroke: "var(--pig-prussian)",
                    strokeWidth: 2.8,
                    strokeLinecap: "round",
                    strokeLinejoin: "round"
                  }),
                  geom.callouts.map((lb) => h("g", { key: lb.text },
                    h("line", {
                      x1: geom.R + 2,
                      y1: lb.origY.toFixed(1),
                      x2: geom.R + 9,
                      y2: lb.y.toFixed(1),
                      stroke: CALLOUT_COLORS[lb.tone] || "var(--bench-copy)",
                      strokeWidth: 1,
                      opacity: 0.65
                    }),
                    h("text", {
                      x: geom.R + 12,
                      y: (lb.y + 4).toFixed(1),
                      fontSize: geom.ef,
                      className: "wp-callout",
                      style: { fill: CALLOUT_COLORS[lb.tone] || "var(--bench-light)" }
                    }, lb.text)
                  ))
                ),

                h("g", null,
                  h("text", { x: geom.L, y: geom.S_T - 8, fontSize: geom.tf }, "Per-block weight change dW/W (%)"),
                  h("line", { x1: geom.L, y1: geom.S_T, x2: geom.R, y2: geom.S_T, stroke: "var(--die-line)", strokeWidth: 1 }),
                  h("line", { x1: geom.L, y1: geom.S_B, x2: geom.R, y2: geom.S_B, stroke: "var(--die-edge)", strokeWidth: 1 }),
                  geom.dwBars.map((b) => b.kind === "lock"
                    ? h("circle", { key: "dw-0", cx: b.cx.toFixed(1), cy: b.cy.toFixed(1), r: 2.5, fill: "var(--die-face)" })
                    : h("rect", {
                        key: "dw-" + b.i,
                        x: b.x.toFixed(1),
                        y: b.y.toFixed(1),
                        width: b.w.toFixed(1),
                        height: b.h.toFixed(1),
                        rx: b.kind === "pending" ? 0 : 1.5,
                        fill: b.kind === "edited" ? "var(--pig-prussian)" : (b.kind === "untouched" ? "var(--die-edge)" : "var(--die-free)"),
                        opacity: b.kind === "edited" ? 0.85 : 0.65
                      })
                  ),
                  !geom.compact && h("text", { x: geom.R + 10, y: geom.S_T + 13, fontSize: geom.tf }, "peak " + geom.maxDw.toFixed(2) + "%")
                ),

                h("g", null,
                  h("circle", {
                    cx: geom.lock0.cx.toFixed(1),
                    cy: geom.lock0.cy.toFixed(1),
                    r: 4.5,
                    fill: hasBreach ? "var(--die-alert)" : "var(--die-face)",
                    stroke: "var(--bench-screen)",
                    strokeWidth: 1.8
                  }),
                  geom.frontier && h("g", null,
                    (!isDone || st === "replaying" || st === "failed") && h("line", {
                      x1: geom.frontier.cx.toFixed(1),
                      y1: geom.T,
                      x2: geom.frontier.cx.toFixed(1),
                      y2: geom.B,
                      stroke: st === "failed" ? "var(--die-alert)" : "var(--pig-prussian)",
                      strokeWidth: 1.2,
                      strokeDasharray: "3 4",
                      opacity: 0.78
                    }),
                    (!isDone || st === "replaying" || st === "failed") && h("circle", {
                      cx: geom.frontier.cx.toFixed(1),
                      cy: geom.frontier.cy.toFixed(1),
                      r: 9,
                      fill: st === "failed" ? "var(--die-alert)" : "var(--pig-prussian)",
                      opacity: 0.24
                    }),
                    h("circle", {
                      cx: geom.frontier.cx.toFixed(1),
                      cy: geom.frontier.cy.toFixed(1),
                      r: 4.5,
                      fill: st === "failed" ? "var(--die-alert)" : "var(--pig-prussian)",
                      stroke: "var(--bench-screen)",
                      strokeWidth: 1.8
                    })
                  ),
                  focusIdx !== null && geom.pts[focusIdx] && h("g", null,
                    h("line", {
                      x1: geom.pts[focusIdx].px.toFixed(1),
                      y1: geom.T,
                      x2: geom.pts[focusIdx].px.toFixed(1),
                      y2: geom.S_B,
                      stroke: "var(--bench-light)",
                      strokeWidth: pinnedIdx !== null ? 1.5 : 1,
                      strokeDasharray: pinnedIdx !== null ? undefined : "3 3",
                      opacity: pinnedIdx !== null ? 0.75 : 0.45
                    }),
                    h("circle", { cx: geom.pts[focusIdx].px.toFixed(1), cy: geom.pts[focusIdx].yc.toFixed(1), r: 4.5, fill: "var(--bench-screen)", stroke: "var(--die-face)", strokeWidth: 2 }),
                    h("circle", { cx: geom.pts[focusIdx].px.toFixed(1), cy: geom.pts[focusIdx].yw.toFixed(1), r: 4.5, fill: "var(--bench-screen)", stroke: "var(--die-alert)", strokeWidth: 2 }),
                    geom.pts[focusIdx].yl !== null && h("circle", { cx: geom.pts[focusIdx].px.toFixed(1), cy: geom.pts[focusIdx].yl.toFixed(1), r: 5.5, fill: "var(--pig-prussian)", stroke: "var(--bench-light)", strokeWidth: 2 })
                  )
                ),

                h("rect", {
                  x: geom.L,
                  y: geom.T,
                  width: geom.W,
                  height: geom.S_B - geom.T,
                  fill: "transparent",
                  style: { cursor: "crosshair" },
                  onPointerMove: (ev) => setHoverIdx(idxFromClientX(ev.currentTarget.getBoundingClientRect(), ev.clientX)),
                  onPointerLeave: () => setHoverIdx(null),
                  onClick: (ev) => {
                    const idx = idxFromClientX(ev.currentTarget.getBoundingClientRect(), ev.clientX);
                    setPinnedIdx((prev) => (prev === idx ? null : idx));
                    setHoverIdx(idx);
                  }
                })
              )
            ),

            h("div", { className: "wp-loupe", "aria-live": "polite" },
              h("div", { className: "wp-loupe-cell" },
                h("span", { className: "t-title wp-loupe-k" }, loupe.roleHeading),
                h("strong", { className: "t-code wp-loupe-v" }, loupe.matLabel),
                h("span", { className: "t-body wp-loupe-sub" }, loupe.stateSub)
              ),
              h("div", { className: "wp-loupe-cell" },
                h("span", { className: "t-title wp-loupe-k" }, "Correct Path"),
                h("strong", { className: "t-code wp-loupe-v", "data-tone": "correct" }, loupe.corrNormText),
                h("span", { className: "t-body wp-loupe-sub" }, "Curved turn RMS")
              ),
              h("div", { className: "wp-loupe-cell" },
                h("span", { className: "t-title wp-loupe-k" }, "Wrong Path dist"),
                h("strong", { className: "t-code wp-loupe-v", "data-tone": "wrong" }, loupe.origDistText),
                h("span", { className: "wp-loupe-bar", "aria-hidden": true }, h("i", { style: { width: Math.round(loupe.origFrac * 100) + "%", background: "var(--die-alert)" } })),
                h("span", { className: "t-body wp-loupe-sub" }, "Before solve")
              ),
              h("div", { className: "wp-loupe-cell" },
                h("span", { className: "t-title wp-loupe-k" }, "Edited model dist"),
                h("strong", { className: "t-code wp-loupe-v", "data-tone": "live" }, loupe.liveText),
                h("span", { className: "wp-loupe-bar", "aria-hidden": true }, h("i", { style: { width: Math.round(loupe.liveFrac * 100) + "%", background: "var(--pig-prussian)" } })),
                h("span", { className: "t-body wp-loupe-sub" }, loupe.liveSub)
              ),
              h("div", { className: "wp-loupe-cell" },
                h("span", { className: "t-title wp-loupe-k" }, "Linear closure"),
                h("strong", { className: "t-code wp-loupe-v", "data-tone": loupe.closedTone }, loupe.closedText),
                h("span", { className: "t-body wp-loupe-sub" }, loupe.closedSub)
              ),
              h("div", { className: "wp-loupe-cell" },
                h("span", { className: "t-title wp-loupe-k" }, "Weight shift"),
                h("strong", { className: "t-code wp-loupe-v" }, loupe.dwText),
                h("span", { className: "t-body wp-loupe-sub" }, loupe.cleanSub)
              )
            )
          )
        )
      ),

      h("div", { className: "wp-side-stack", ref: comparisonRef },
        h(T.Section, {
          kind: "compare",
          asks: "Shared RMS comparison against unedited wrong trace & references",
          title: "Model & reference comparison"
        }, compareTable),
        passCompareSection
      )
      ),

      h(T.Section, {
        kind: "reference",
        asks: "What are the individual block readings, calculation conditions, and run logs?",
        title: "Block readings & method notes"
      },
        h(T.Disclosure, { title: "Block-by-block readings (0a–34f)" },
          h("div", { className: "wp-table-wrap" },
            h("table", { className: "wp-table", "aria-label": "70-block computational trace readings" },
              h("thead", null,
                h("tr", null,
                  ["Block", "Causal role", "Correct ||T_c||", "Wrong dist", "Revision dist", "Linear closed", "dW/W", "Clean shift"].map((col) =>
                    h("th", { key: col, scope: "col", className: "t-title" }, col)
                  )
                )
              ),
              h("tbody", null,
                Array.from({ length: n }, (_, k) => {
                  const row = inspectBlockAt(path, k, h1, pinnedIdx === k);
                  const mat = m[k] || ("#" + k);
                  return h("tr", { key: mat, "data-pinned": pinnedIdx === k ? "true" : undefined },
                    h("td", { className: "t-code" },
                      h("button", {
                        type: "button",
                        className: "wp-block-pick t-code",
                        onClick: () => {
                          setPinnedIdx((prev) => (prev === k ? null : k));
                          setHoverIdx(k);
                          stageRef.current && stageRef.current.focus();
                        }
                      }, mat)
                    ),
                    h("td", { className: "t-meta" }, humanRole(mat)),
                    h("td", { className: "t-code" }, row.corrNormText),
                    h("td", { className: "t-code" }, row.origDistText),
                    h("td", { className: "t-code" }, row.liveText),
                    h("td", { className: "t-code" }, row.closedText),
                    h("td", { className: "t-code" }, row.dwText),
                    h("td", { className: "t-code" }, row.cleanSub.replace("Clean shift ", ""))
                  );
                })
              )
            )
          )
        ),
        h(T.Disclosure, { title: "Method conditions, stop rule & recent run output" },
          h("div", { className: "wp-notes" },
            h("ul", { className: "wp-conditions t-body" },
              h("li", null, "Curves plot real un-normalized turn RMS norms ||T(k)|| across all 70 causal blocks (0a–34f); Spotless Correct Trace is never flattened to 0.0."),
              h("li", null, "Linear closure = (RMS_orig − RMS_revision) / RMS_orig across solved diverging blocks (0f–34f), with prefix control 0a locked at exact 0.0."),
              h("li", null, "Conditions: Step scale " + fmtNum(ms.step_scale, 2) + " · " + stayWord + " · " + donorWord + (ms.localized_live_differential ? " · Live differential" : "") + " · Zero tokens · Zero DTW."),
              h("li", null, "Clean-answer shift is a read-only diagnostic and never blocks checkpoint promotion or stopping."),
              stopNote && h("li", null, stopNote),
              h("li", null, "Run: " + slug + " (" + POLL_MS + " ms poll) · " + humanPhase(ms.phase, st))
            ),
            logTail.length > 0 && h(T.Code, { label: "Recent run output (" + logTail.length + " lines)" }, logTail.join("\n"))
          )
        )
      )
    );
  }

  ReactDOM.createRoot(document.getElementById("root")).render(h(TraceWorkspace));
})();
</script>
</body>
</html>
"""

# ============================================================================
_WEB_APP_BASE = (
    _WEB_APP_TEMPLATE
    .replace("__TORAD_HEAD_INCLUDES__", TORAD_HEAD_INCLUDES)
    .replace("__SHARED_FIGURE_CSS__", _SHARED_FIGURE_CSS.strip())
    .replace("__WEB_ONLY_CSS__", _WEB_ONLY_CSS.strip())
    .replace("__SHARED_CORE_JS__", _SHARED_CORE_JS.strip())
)


def render_path_card_html(initial_snapshot: dict[str, Any], poll_ms: int = 1500) -> str:
    """Embed the first read safely. Subsequent reads use the same local HTTP endpoint."""
    data = json.dumps(initial_snapshot, separators=(",", ":"), allow_nan=False)
    return (
        _WEB_APP_BASE
        .replace("__SAFE_POLL__", str(max(1000, int(poll_ms))))
        .replace("__SAFE_JSON__", data.replace("<", "\\u003c"))
    )


def _build_compare_refs(raw_compares: list[str]) -> list[dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[2]
    compare_refs: list[dict[str, Any]] = []
    for raw_c in raw_compares:
        cpath, clabel = _parse_compare_arg(raw_c)
        if not cpath.exists():
            rel = raw_c.split("=", 1)[1] if ("=" in raw_c and not Path(raw_c).exists()) else raw_c
            alt = (repo_root / rel).resolve()
            if alt.exists():
                cpath = alt
        ref = build_compact_reference(cpath, label=clabel)
        if ref is not None:
            compare_refs.append(ref)
    return compare_refs


def _resolve_active_run(default_run_dir: Path, follow_file: Path | None) -> Path:
    if follow_file is not None and follow_file.is_file():
        try:
            raw = follow_file.read_text(encoding="utf-8").strip()
            if raw:
                cand = Path(raw)
                if not cand.is_absolute():
                    cand = (Path(__file__).resolve().parents[2] / cand).resolve()
                if cand.is_dir():
                    return cand
        except OSError:
            pass
    return default_run_dir


def _serve_live(
    run_dir: Path,
    raw_compares: list[str],
    poll_ms: int,
    port: int,
    follow_file: Path | None = None,
) -> int:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _dispatch(self, head_only: bool) -> None:
            if try_serve_torad_asset(self, head_only=head_only):
                return
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            cur_run = _resolve_active_run(run_dir, follow_file)
            if path == "/api/snap":
                snap = build_snapshot(cur_run, compare_refs=_build_compare_refs(raw_compares))
                body = json.dumps(snap, separators=(",", ":"), allow_nan=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            if path in ("/", "/index.html"):
                snap = build_snapshot(cur_run, compare_refs=_build_compare_refs(raw_compares))
                body = render_path_card_html(
                    snap,
                    poll_ms=poll_ms,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            self.send_error(404)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch(head_only=False)

        def do_HEAD(self) -> None:  # noqa: N802
            self._dispatch(head_only=True)

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    follow_msg = f" following {follow_file}" if follow_file else f" run={run_dir.name}"
    print(
        f"Serving live 3-trace workspace at http://127.0.0.1:{srv.server_port}/ (polling /api/snap every {poll_ms} ms,{follow_msg})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Render the 3-Trace Computational Proof workspace & Splice feed HTML.")
    ap.add_argument("--run", default=DEFAULT_RUN, help="Primary run directory path")
    ap.add_argument("--follow-file", default="", help="Optional pointer file whose path switches the active live run automatically")
    ap.add_argument("--poll-ms", type=int, default=1500, help="Refresh interval (at least 1000 ms)")
    ap.add_argument("--compare", action="append", help="Comparison run [label=]path")
    ap.add_argument("--port", "--serve", type=int, default=8093)
    ap.add_argument("--json", action="store_true", help="Print a single JSON snapshot instead of serving")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    follow = Path(args.follow_file).resolve() if args.follow_file else None
    comparisons = args.compare if args.compare else ([str(DEFAULT_COMPARISON)] if run == DEFAULT_RUN else [])
    if args.json:
        print(json.dumps(build_snapshot(run, compare_refs=_build_compare_refs(comparisons)), allow_nan=False))
        return 0
    return _serve_live(run, comparisons, args.poll_ms, args.port, follow_file=follow)


if __name__ == "__main__":
    raise SystemExit(main())
