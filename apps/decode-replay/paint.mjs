// Canvas consumes resolved token values. The evidence drawer uses Day;
// the full-viewport instrument uses Temple.
function readPaint(element) {
  const style = getComputedStyle(element);
  const keys = [
    "ground", "terminal-fill", "ink-strong", "ink-quiet", "ink-faint", "rule", "boundary",
    "cta-fill", "cta-hover", "cta-ink", "selected-fill", "pig-prussian", "pig-ormolu",
    "pig-vermilion", "pig-verdigris", "lab-paper", "lab-mint", "lab-sun", "bench-ink",
    "bench-screen", "bench-light", "bench-copy", "die-face", "die-edge", "die-line",
    "die-free", "die-alert", "font-mono", "font-sans"
  ];
  return Object.fromEntries(keys.map(key => [key, style.getPropertyValue("--" + key).trim()]));
}

export const paper = readPaint(document.body);
export const bench = readPaint(document.getElementById("internal"));
