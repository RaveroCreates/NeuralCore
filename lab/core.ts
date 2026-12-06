export type Activation =
  | "relu"
  | "leaky_relu"
  | "sigmoid"
  | "linear"
  | "softmax";
export type Loss = "mse" | "cross_entropy" | "binary_cross_entropy";
export type Layer = { size: number; activation: Activation; alpha?: number };
export type Params = { weights: number[][]; bias: number[] };
export type Sample = {
  name: string;
  x: number[];
  y?: number[];
  split?: "train" | "validation";
};
export type Pixels = {
  width: number;
  height: number;
  channels: 1 | 3;
  layout: "HWC" | "CHW";
  scale: number;
  offset: number;
};
export type Frame = {
  epoch: number;
  params: Params[];
  loss?: number;
  valLoss?: number;
  accuracy?: number;
};
export type Run = {
  version: 1;
  name: string;
  inputSize: number;
  layers: Layer[];
  loss: Loss;
  features: string[];
  labels: string[];
  examples: Sample[];
  frames: Frame[];
  image?: Pixels;
  lossReduction?: "sum" | "mean";
  execution?: { engine: string; sourceSha256: string; gitCommit: string | null; javaVersion: string; command: string[]; configuration: object; effectiveWorkers: number; elapsedSeconds: number };
};
export type Trace = ReturnType<typeof forward>;
export function forward(layers: Layer[], params: Params[], input: number[]) {
  const a = [input],
    z: number[][] = [];
  layers.forEach((layer, l) => {
    const p = params[l],
      values = p.bias.slice();
    for (let i = 0; i < a[l].length; i++)
      for (let j = 0; j < values.length; j++)
        values[j] += a[l][i] * p.weights[i][j];
    z.push(values);
    let out: number[];
    if (layer.activation === "softmax") {
      const max = values.reduce((v, x) => Math.max(x, v), -Infinity),
        exp = values.map((x) => Math.exp(x - max)),
        total = exp.reduce((v, x) => v + x, 0);
      out = exp.map((x) => x / total);
    } else
      out = values.map((x) =>
        layer.activation === "sigmoid"
          ? 1 / (1 + Math.exp(-x))
          : layer.activation === "relu"
            ? Math.max(0, x)
            : layer.activation === "leaky_relu" && x <= 0
              ? x * (layer.alpha ?? 0.01)
              : x,
      );
    if (!out.every(Number.isFinite) || !values.every(Number.isFinite))
      throw Error(
        "A layer overflowed. Reduce input values or the learning rate.",
      );
    a.push(out);
  });
  return { a, z, output: a[a.length - 1] };
}
export function localDerivative(
  layer: Layer,
  z: number[],
  a: number[],
  up: number[],
) {
  if (layer.activation === "softmax") {
    const dot = up.reduce((s, g, i) => s + g * a[i], 0);
    return up.map((g, i) => a[i] * (g - dot));
  }
  return up.map(
    (g, i) =>
      g *
      (layer.activation === "relu"
        ? Number(z[i] > 0)
        : layer.activation === "leaky_relu" && z[i] <= 0
          ? (layer.alpha ?? 0.01)
          : layer.activation === "sigmoid"
            ? a[i] * (1 - a[i])
            : 1),
  );
}
export function upstream(p: Params, delta: number[]) {
  return p.weights.map((row) => row.reduce((s, w, j) => s + w * delta[j], 0));
}
export function backward(
  run: Pick<Run, "layers" | "loss" | "lossReduction">,
  p: Params[],
  t: Trace,
  y: number[],
) {
  const out = t.output,
    n = out.length,
    eps = 1e-15;
  const div =
    run.lossReduction === "mean" || (!run.lossReduction && run.loss === "mse")
      ? n
      : 1;
  let loss = 0;
  const gradient = out.map((v, i) => {
    const q = Math.max(eps, Math.min(1 - eps, v)),
      target = y[i];
    if (run.loss === "mse") {
      loss += (v - target) ** 2;
      return (2 * (v - target)) / div;
    }
    if (run.loss === "cross_entropy") {
      if (target) loss -= target * Math.log(Math.max(Number.MIN_VALUE, v));
      return -target / (v + eps) / div;
    }
    loss -= target * Math.log(q) + (1 - target) * Math.log(1 - q);
    return ((1 - target) / (1 - q) - target / q) / div;
  });
  const delta: number[][] = [];
  let g = gradient;
  for (let l = p.length - 1; l >= 0; l--) {
    delta[l] =
      l === p.length - 1 &&
      run.loss === "cross_entropy" &&
      run.layers[l].activation === "softmax"
        ? out.map((v, i) => (v * y.reduce((s, k) => s + k, 0) - y[i]) / div)
        : localDerivative(run.layers[l], t.z[l], t.a[l + 1], g);
    g = upstream(p[l], delta[l]);
  }
  return { loss: loss / div, delta, inputGradient: g };
}
export function sensitivity(
  run: Run,
  p: Params[],
  t: Trace,
  layer: number,
  index: number,
) {
  let g = t.a[layer].map((_, i) => Number(i === index));
  for (let l = layer - 1; l >= 0; l--)
    g = upstream(p[l], localDerivative(run.layers[l], t.z[l], t.a[l + 1], g));
  return g;
}
export function initial(input: number, layers: Layer[], seed = 37): Params[] {
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  return layers.map((layer) => {
    const bound = Math.sqrt(6 / (input + layer.size)),
      weights = Array.from({ length: input }, () =>
        Array.from({ length: layer.size }, () => (random() * 2 - 1) * bound),
      );
    input = layer.size;
    return { weights, bias: Array(input).fill(0) };
  });
}
export function updateBatch(
  run: Run,
  p: Params[],
  samples: Sample[],
  lr: number,
) {
  const grad = p.map((v) => ({
    weights: v.weights.map((row) => row.map(() => 0)),
    bias: v.bias.map(() => 0),
  }));
  let loss = 0;
  for (const s of samples) {
    const t = forward(run.layers, p, s.x),
      b = backward(run, p, t, s.y!);
    loss += b.loss;
    grad.forEach((v, l) =>
      b.delta[l].forEach((d, j) => {
        v.bias[j] += d;
        for (let i = 0; i < t.a[l].length; i++)
          v.weights[i][j] += d * t.a[l][i];
      }),
    );
  }
  const rate = lr / samples.length;
  p.forEach((v, l) =>
    v.bias.forEach((_, j) => {
      v.bias[j] -= rate * grad[l].bias[j];
      v.weights.forEach((row, i) => (row[j] -= rate * grad[l].weights[i][j]));
    }),
  );
  return loss;
}
export const argmax = (v: number[]) =>
  v.reduce((b, x, i) => (x > v[b] ? i : b), 0);
export function metrics(run: Run, p: Params[], samples: Sample[]) {
  if (!samples.length) return {};
  let loss = 0,
    correct = 0;
  for (const s of samples) {
    const t = forward(run.layers, p, s.x);
    loss += backward(run, p, t, s.y!).loss;
    correct += Number(
      t.output.length === 1
        ? t.output[0] >= 0.5 === s.y![0] >= 0.5
        : argmax(t.output) === argmax(s.y!),
    );
  }
  return {
    valLoss: loss / samples.length,
    ...(run.loss === "mse" ? {} : { accuracy: correct / samples.length }),
  };
}
export const maxBytes = 64 * 1024 * 1024;
export function frameBytes(input: number, layers: Layer[]) {
  return layers.reduce((s, l) => {
    const bytes = (input + 1) * l.size * 32 + input * 64;
    input = l.size;
    return s + bytes;
  }, 1024);
}
export function validate(raw: unknown): Run {
  const r = raw as Run,
    fail = (s: string): never => {
      throw Error("Invalid .ncrun: " + s);
    };
  const vec = (v: unknown, n: number) =>
    Array.isArray(v) && v.length === n && v.every(Number.isFinite);
  if (
    !r ||
    r.version !== 1 ||
    typeof r.name !== "string" ||
    !Number.isSafeInteger(r.inputSize) ||
    r.inputSize < 1 ||
    r.inputSize > 1000000
  )
    fail("unsupported version or input size");
  if (
    !Array.isArray(r.layers) ||
    !r.layers.length ||
    r.layers.length > 128 ||
    r.layers.some(
      (l) =>
        !l ||
        !Number.isSafeInteger(l.size) ||
        l.size < 1 ||
        !["linear", "sigmoid", "relu", "leaky_relu", "softmax"].includes(
          l.activation,
        ) ||
        (l.alpha !== undefined && !Number.isFinite(l.alpha)),
    )
  )
    fail("invalid dense architecture");
  if (
    !["mse", "binary_cross_entropy", "cross_entropy"].includes(r.loss) ||
    (r.lossReduction && !["sum", "mean"].includes(r.lossReduction))
  )
    fail("unsupported loss");
  if (!Array.isArray(r.frames) || !r.frames.length) fail("missing parameters");
  let prev = -1;
  for (const f of r.frames) {
    if (
      !Number.isSafeInteger(f.epoch) ||
      f.epoch <= prev ||
      !Array.isArray(f.params) ||
      f.params.length !== r.layers.length
    )
      fail("invalid checkpoint");
    prev = f.epoch;
    for (const m of [f.loss, f.accuracy, f.valLoss])
      if (m !== undefined && !Number.isFinite(m)) fail("non-finite metric");
    f.params.forEach((p, l) => {
      if (
        !p ||
        !vec(p.bias, r.layers[l].size) ||
        !Array.isArray(p.weights) ||
        p.weights.length !== (l ? r.layers[l - 1].size : r.inputSize) ||
        !p.weights.every((row) => vec(row, r.layers[l].size))
      )
        fail("parameter dimensions at layer " + (l + 1));
    });
  }
  const out = r.layers.at(-1)!.size;
  for (const [labels, n] of [
    [r.features, r.inputSize],
    [r.labels, out],
  ] as const)
    if (
      !Array.isArray(labels) ||
      (labels.length !== 0 && labels.length !== n) ||
      labels.some((x) => typeof x !== "string")
    )
      fail("feature or output labels");
  if (
    !Array.isArray(r.examples) ||
    r.examples.some(
      (s) =>
        !s ||
        typeof s.name !== "string" ||
        !vec(s.x, r.inputSize) ||
        (s.y !== undefined && !vec(s.y, out)),
    )
  )
    fail("example dimensions");
  if (r.image) {
    const m = r.image;
    if (
      !Number.isInteger(m.width) ||
      !Number.isInteger(m.height) ||
      m.width < 1 ||
      m.height < 1 ||
      ![1, 3].includes(m.channels) ||
      m.width * m.height * m.channels !== r.inputSize ||
      !["HWC", "CHW"].includes(m.layout) ||
      ![m.scale, m.offset].every(Number.isFinite)
    )
      fail("image preprocessing dimensions");
  }
  return r;
}
