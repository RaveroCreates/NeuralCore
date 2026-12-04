import fs from "node:fs";
import assert from "node:assert/strict";
import { validate, forward, backward } from "../lab/core.ts";
const load = (name) =>
  JSON.parse(fs.readFileSync(".lab-checks/" + name, "utf8"));
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, a + " != " + b);
for (const kind of ["java", "torch", "keras"]) {
  const run = validate(load(kind + ".ncrun")),
    ref = load(kind + "-reference.json"),
    t = forward(run.layers, run.frames[0].params, [2, -1]),
    b = backward(run, run.frames[0].params, t, [2]);
  close(t.output[0], ref.prediction);
  b.delta.forEach((layer, l) =>
    layer.forEach((v, i) => close(v, ref.delta[l][i])),
  );
  const java = load("java.ncrun");
  for (const [l, p] of run.frames[1].params.entries()) {
    p.weights.forEach((row, i) =>
      row.forEach((v, j) => close(v, java.frames[1].params[l].weights[i][j])),
    );
    p.bias.forEach((v, j) => close(v, java.frames[1].params[l].bias[j]));
  }
}
assert.equal(validate(load("converted.ncrun")).frames.length, 1);
assert.equal(validate(load("notebook/training.ncrun")).frames.length, 21);
console.log(
  "Verified predictions, sample gradients and recorded parameter updates across Java, Torch and Keras.",
);
