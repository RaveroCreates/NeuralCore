import fs from "node:fs";
import { initial, updateBatch, metrics } from "../lab/core.ts";
import type { Run } from "../lab/core.ts";
const rows = fs
  .readFileSync("public/iris.csv", "utf8")
  .trim()
  .split(/\r?\n/)
  .map((s) => s.split(","));
const labels = ["Setosa", "Versicolor", "Virginica"];
const examples = rows.map((r, i) => ({
  name:
    labels[Math.floor(i / 50)] + " · " + String((i % 50) + 1).padStart(2, "0"),
  x: r.slice(0, 4).map(Number),
  y: labels.map((_, j) => Number(j === Math.floor(i / 50))),
  split: (i % 5 === 0 ? "validation" : "train") as "train" | "validation",
}));
const run: Run = {
  version: 1,
  name: "Iris classifier",
  inputSize: 4,
  features: ["Sepal length", "Sepal width", "Petal length", "Petal width"],
  labels,
  layers: [
    { size: 6, activation: "relu" },
    { size: 4, activation: "sigmoid" },
    { size: 3, activation: "softmax" },
  ],
  loss: "cross_entropy",
  examples,
  frames: [],
};
const p = initial(4, run.layers, 11),
  train = examples.filter((s) => s.split === "train"),
  val = examples.filter((s) => s.split === "validation");
let seed = 52;
for (let epoch = 0; epoch <= 100; epoch++) {
  let loss = 0;
  if (epoch) {
    for (let i = train.length - 1; i; i--) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const j = seed % (i + 1);
      [train[i], train[j]] = [train[j], train[i]];
    }
    for (let i = 0; i < train.length; i += 8)
      loss += updateBatch(run, p, train.slice(i, i + 8), 0.04);
  }
  run.frames.push({
    epoch,
    params: structuredClone(p),
    ...(epoch ? { loss: loss / train.length } : {}),
    ...metrics(run, p, val),
  });
}
fs.writeFileSync("public/iris.ncrun", JSON.stringify(run));
