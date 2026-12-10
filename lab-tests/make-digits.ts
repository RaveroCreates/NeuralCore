import fs from "node:fs";
import { initial, updateBatch, metrics } from "../lab/core.ts";
import type { Run, Sample } from "../lab/core.ts";

// scikit-learn `load_digits`: 1797 handwritten digits, 8x8 pixels, values 0-16.
const rows = fs
  .readFileSync("public/digits.csv", "utf8")
  .trim()
  .split(/\r?\n/)
  .map((s) => s.split(",").map(Number));

const labels = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
const features = Array.from({ length: 64 }, (_, i) => "Pixel " + ((i % 8) + 1) + "," + (Math.floor(i / 8) + 1));

const seen: Record<number, number> = {};
const all: Sample[] = rows.map((r, i) => {
  const digit = r[64];
  seen[digit] = (seen[digit] ?? 0) + 1;
  return {
    name: "Digit " + digit + " · " + String(seen[digit]).padStart(3, "0"),
    x: r.slice(0, 64).map((v) => v / 16),
    y: labels.map((_, j) => Number(j === digit)),
    split: (i % 5 === 0 ? "validation" : "train") as "train" | "validation",
  };
});

const layers = [
  { size: 16, activation: "relu" as const },
  { size: 10, activation: "softmax" as const },
];

const train = all.filter((s) => s.split === "train");
const val = all.filter((s) => s.split === "validation");

// Browsable subset keeps the recording small; training uses every sample.
const quota: Record<string, number> = {};
const examples = all.filter((s) => {
  const d = s.name.slice(6, 7);
  quota[d] = (quota[d] ?? 0) + 1;
  return quota[d] <= 15;
});

const EPOCHS = Number(process.env.EPOCHS ?? 120);
const LR = Number(process.env.LR ?? 0.5);
const BATCH = Number(process.env.BATCH ?? 16);
const SEED = Number(process.env.SEED ?? 11);

const run: Run = {
  version: 1,
  name: "Handwritten digits",
  inputSize: 64,
  features,
  labels,
  layers,
  loss: "cross_entropy",
  image: { width: 8, height: 8, channels: 1, layout: "HWC", scale: 1 / 255, offset: 0 },
  examples,
  frames: [],
};

const p = initial(64, layers, SEED);
const order = train.slice();
let seed = 97;
for (let epoch = 0; epoch <= EPOCHS; epoch++) {
  let loss = 0;
  if (epoch) {
    for (let i = order.length - 1; i; i--) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const j = seed % (i + 1);
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (let i = 0; i < order.length; i += BATCH)
      loss += updateBatch(run, p, order.slice(i, i + BATCH), LR);
  }
  run.frames.push({
    epoch,
    params: structuredClone(p),
    ...(epoch ? { loss: loss / order.length } : {}),
    ...metrics(run, p, val),
  });
}

const last = run.frames[run.frames.length - 1];
console.log("epochs", EPOCHS, "lr", LR, "batch", BATCH, "seed", SEED,
  "loss", last.loss?.toFixed(4), "valLoss", last.valLoss?.toFixed(4),
  "accuracy", ((last.accuracy ?? 0) * 100).toFixed(2) + "%");

if (!process.env.TUNE) {
  fs.writeFileSync("public/digits.ncrun", JSON.stringify(run));
  console.log("wrote public/digits.ncrun",
    (fs.statSync("public/digits.ncrun").size / 1048576).toFixed(2) + " MB",
    "train", train.length, "val", val.length, "examples", examples.length);
}
