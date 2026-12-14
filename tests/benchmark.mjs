import test from 'node:test';
import assert from 'node:assert/strict';
import {
  classStats,
  mostConfused,
  mean,
  stdev,
  rankColumn,
  pointsFor,
  validDetail,
  practiceData,
  metrics,
} from '../frontend/metrics.js';

test('average tied ranks and omit missing results', () => {
  const values = { a: 1, b: 0.5, c: 0.5, d: 0, e: null };
  const models = [...Object.keys(values), 'absent'];
  const cells = Object.fromEntries(Object.entries(values).map(([m, acc]) => [m, { set: { acc } }]));
  const ranks = rankColumn({ models, cells }, 'acc', 'set');
  assert.deepEqual(
    models.map((m) => ranks.get(m)?.rank),
    [1, 2.5, 2.5, 4, undefined, undefined],
  );
  assert.equal(ranks.get('b').n, 4);
});

test('statistics use sample spread and leave undefined values blank', () => {
  assert.equal(mean([0.25, 0.75]), 0.5);
  assert.equal(stdev([1, 2, 3]), 1);
  assert.equal(stdev([0.75]), null);
  assert.equal(mean([]), null);
  const matrix = [
    [4, 1, 0],
    [2, 3, 0],
    [0, 0, 0],
  ];
  const stats = classStats(matrix);
  assert.deepEqual(stats[0], { support: 5, precision: 4 / 6, recall: 4 / 5, f1: 8 / 11 });
  assert.deepEqual(stats[2], { support: 0, precision: null, recall: null, f1: null });
  assert.deepEqual(mostConfused(matrix), { i: 0, j: 1, total: 3 });
  assert.equal(
    mostConfused([
      [4, 0],
      [0, 3],
    ]),
    null,
  );
});

test('matrix shape and counts must match the labels', () => {
  const classes = ['x', 'y'];
  for (const matrix of [
    [],
    [[1], [2]],
    [
      [0, -1],
      [1, 0],
    ],
    [
      [1.2, 0],
      [0, 2],
    ],
  ])
    assert.equal(validDetail({ classes, matrix }), false);
  assert.equal(
    validDetail({
      classes,
      matrix: [
        [0, 1],
        [2, 3],
      ],
    }),
    true,
  );
});

test('ignore invalid risk points and sort by coverage', () => {
  const risk_coverage = [
    null,
    { coverage: 0.6, risk: 0.1 },
    { coverage: 0, risk: 0 },
    { coverage: 0.3, risk: 0 },
    { coverage: 0.7, risk: 1.1 },
    { coverage: NaN, risk: 0.1 },
  ];
  assert.deepEqual(pointsFor({ risk_coverage }), [risk_coverage[3], risk_coverage[1]]);
  assert.deepEqual(pointsFor({}), []);
});

test('practice scores are repeatable and agree with each displayed matrix', () => {
  const demo = practiceData();
  assert.deepEqual(demo, practiceData());
  assert.equal(demo.practice, true);
  for (const model of demo.models)
    for (const dataset of demo.datasets) {
      const c = demo.cells[model][dataset];
      assert.ok(validDetail(c.detail));
      const stats = classStats(c.detail.matrix);
      assert.equal(
        stats.reduce((sum, s) => sum + s.support, 0),
        120,
      );
      assert.equal(c.scores.macro_f1[c.detail.seed], mean(stats.map((s) => s.f1)));
      assert.equal(c.scores.balanced_acc[c.detail.seed], mean(stats.map((s) => s.recall)));
      assert.ok(pointsFor(c.detail).length > 1);
      for (const metric of Object.keys(metrics)) {
        const values = Object.values(c.scores[metric]);
        assert.equal(values.length, 3);
        assert.ok(values.every((n) => n >= 0 && n <= 1));
        assert.equal(mean(values), c[metric]);
        assert.equal(stdev(values), c.spread[metric]);
      }
    }
});
