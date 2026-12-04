import { test } from "node:test";
import assert from "node:assert/strict";
import {
  forward,
  backward,
  updateBatch,
  sensitivity,
  validate,
} from "../lab/core.ts";
import type { Run } from "../lab/core.ts";
const p = [
  {
    weights: [
      [1, -0.5],
      [0.5, -1],
    ],
    bias: [0.5, 0.5],
  },
  { weights: [[2], [-1]], bias: [0.25] },
];
const r: Run = {
  version: 1,
  name: "Reference",
  inputSize: 2,
  layers: [
    { size: 2, activation: "relu" },
    { size: 1, activation: "linear" },
  ],
  loss: "mse",
  features: ["a", "b"],
  labels: ["value"],
  examples: [{ name: "One", x: [2, -1], y: [2] }],
  frames: [{ epoch: 0, params: p }],
};
test("one labeled sample traces every source, bias, activation, gradient and SGD update", () => {
  validate(r);
  const t = forward(r.layers, p, [2, -1]);
  assert.deepEqual(t.z, [[2, 0.5], [3.75]]);
  assert.deepEqual(t.a, [[2, -1], [2, 0.5], [3.75]]);
  const edges = p.map((v, l) =>
    v.weights.map((row, i) => row.map((w) => w * t.a[l][i])),
  );
  assert.deepEqual(edges, [
    [
      [2, -1],
      [-0.5, 1],
    ],
    [[4], [-0.5]],
  ]);
  const b = backward(r, p, t, [2]);
  assert.equal(b.loss, 3.0625);
  assert.deepEqual(b.delta, [[7, -3.5], [3.5]]);
  assert.deepEqual(b.inputGradient, [8.75, 7]);
  assert.deepEqual(sensitivity(r, p, t, 2, 0), [2.5, 2]);
  const after = structuredClone(p);
  updateBatch(r, after, r.examples, 0.1);
  p.forEach((v, l) => {
    v.bias.forEach((bias, j) => {
      assert.ok(
        Math.abs(after[l].bias[j] - (bias - 0.1 * b.delta[l][j])) < 1e-12,
      );
      v.weights.forEach((row, i) =>
        assert.ok(
          Math.abs(
            after[l].weights[i][j] - (row[j] - 0.1 * t.a[l][i] * b.delta[l][j]),
          ) < 1e-12,
        ),
      );
    });
  });
});
test("rejects malformed parameters, epochs and examples", () => {
  for (const mutate of [
    (v: Run) => v.frames.push(v.frames[0]),
    (v: Run) => v.frames[0].params[0].weights.pop(),
    (v: Run) => v.examples[0].x.push(Infinity),
  ]) {
    const v = structuredClone(r);
    mutate(v);
    assert.throws(() => validate(v));
  }
});
