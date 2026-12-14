// Pure calculations used by the benchmark and the offline checks.
export const metrics = {
  macro_f1: 'Macro F1',
  balanced_acc: 'Balanced accuracy',
  acc: 'Accuracy',
  auc: 'AUC',
};
export const mean = (values) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);
export function stdev(values) {
  if (values.length < 2) return null;
  const m = mean(values);
  return Math.sqrt(values.reduce((sum, v) => sum + (v - m) ** 2, 0) / (values.length - 1));
}
export function classStats(matrix) {
  const rows = matrix.map((row) => row.reduce((a, b) => a + b, 0));
  const cols = matrix.map((_, i) => matrix.reduce((a, row) => a + row[i], 0));
  return matrix.map((row, i) => {
    const tp = row[i],
      support = rows[i],
      predicted = cols[i];
    return {
      support,
      precision: predicted ? tp / predicted : null,
      recall: support ? tp / support : null,
      f1: support + predicted ? (2 * tp) / (support + predicted) : null,
    };
  });
}
export function mostConfused(matrix) {
  let best = null;
  matrix.forEach((row, i) =>
    row.forEach((n, j) => {
      if (i < j && n + matrix[j][i] > (best?.total || 0)) best = { i, j, total: n + matrix[j][i] };
    }),
  );
  return best;
}
export function rankColumn(data, metric, dataset) {
  const scores = data.models.map((m) => data.cells[m]?.[dataset]?.[metric]).filter(Number.isFinite);
  return new Map(
    data.models.map((m) => {
      const v = data.cells[m]?.[dataset]?.[metric];
      if (!Number.isFinite(v)) return [m, null];
      const better = scores.filter((x) => x > v).length;
      const equal = scores.filter((x) => x === v).length;
      return [m, { rank: better + (equal + 1) / 2, n: scores.length }];
    }),
  );
}
// Only validation-selected thresholds supplied by the run are displayed for saved data.
// The practice path computes its own illustrative points using synthetic predictions.
function curve(cases) {
  return [0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0].flatMap((threshold) => {
    const accepted = cases.filter((c) => c.gap >= threshold && c.matches >= 3);
    if (!accepted.length) return [];
    return [
      {
        threshold,
        coverage: accepted.length / cases.length,
        risk: accepted.filter((c) => c.predicted !== c.truth).length / accepted.length,
      },
    ];
  });
}
function auc(cases, cls) {
  const yes = cases.filter((c) => c.truth === cls),
    no = cases.filter((c) => c.truth !== cls);
  let sum = 0;
  for (const a of yes)
    for (const b of no) {
      const diff = a.probs[cls] - b.probs[cls];
      sum += diff > 0 ? 1 : diff === 0 ? 0.5 : 0;
    }
  return sum / (yes.length * no.length);
}
function toyRun(m, d, seed, classes) {
  let state = 5309 + 15013 * m + 196919 * d + 97 * seed;
  const rand = () => (state = (state * 16807) % 2147483647) / 2147483647;
  const matrix = classes.map(() => classes.map(() => 0));
  const cases = [];
  for (let i = 0; i < 120; i++) {
    const truth = i % classes.length;
    const logits = classes.map((_, j) =>
      Math.exp(rand() * 4 + (j === truth ? 1.3 + ((m + 2 * d) % 3) * 0.34 : 0)),
    );
    const total = logits.reduce((a, b) => a + b);
    const probs = logits.map((x) => x / total);
    const sorted = [...probs].sort((a, b) => b - a);
    const predicted = probs.indexOf(sorted[0]);
    matrix[truth][predicted]++;
    cases.push({
      truth,
      predicted,
      probs,
      gap: sorted[0] - sorted[1],
      matches: Math.floor(2 + 4 * rand()),
    });
  }
  const stats = classStats(matrix);
  return {
    matrix: { classes, matrix, seed, risk_coverage: curve(cases) },
    scores: {
      acc: cases.filter((c) => c.predicted === c.truth).length / cases.length,
      macro_f1: mean(stats.map((x) => x.f1)),
      balanced_acc: mean(stats.map((x) => x.recall)),
      auc: mean(classes.map((_, i) => auc(cases, i))),
    },
  };
}
export function practiceData() {
  const models = ['Demo A', 'Demo B', 'Demo C'];
  const datasets = ['Retinal labels', 'Shapes', 'Textures'];
  const names = [
    ['CNV', 'DME', 'DRUSEN', 'NORMAL'],
    ['Circle', 'Square', 'Triangle'],
    ['Smooth', 'Rough', 'Woven', 'Other'],
  ];
  const cells = {};
  models.forEach((model, m) => {
    cells[model] = {};
    datasets.forEach((dataset, d) => {
      const runs = [0, 1, 2].map((seed) => toyRun(m, d, seed, names[d]));
      const cell = { n_seeds: runs.length, scores: {}, spread: {}, detail: runs[0].matrix };
      for (const metric in metrics) {
        const vals = runs.map((r) => r.scores[metric]);
        cell.scores[metric] = Object.fromEntries(vals.entries());
        cell[metric] = mean(vals);
        cell.spread[metric] = stdev(vals);
      }
      cells[model][dataset] = cell;
    });
  });
  return { exists: true, practice: true, models, datasets, cells };
}
export function validDetail(data) {
  const n = data?.classes?.length;
  return (
    Array.isArray(data?.classes) &&
    n > 0 &&
    data.classes.every((x) => typeof x === 'string') &&
    Array.isArray(data.matrix) &&
    data.matrix.length === n &&
    data.matrix.every(
      (row) =>
        Array.isArray(row) && row.length === n && row.every((v) => Number.isSafeInteger(v) && v >= 0),
    )
  );
}
export function pointsFor(data) {
  if (!Array.isArray(data.risk_coverage)) return [];
  return data.risk_coverage
    .filter(
      (point) =>
        point &&
        [point.risk, point.coverage].every((v) => Number.isFinite(v) && v >= 0 && v <= 1) &&
        point.coverage > 0,
    )
    .sort((a, b) => a.coverage - b.coverage);
}
