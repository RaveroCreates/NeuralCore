import { forward, initial, metrics, updateBatch } from "./core";
import type { Run } from "./core";
let paused = false,
  stopped = false;
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
onmessage = async ({ data }) => {
  if (data.type !== "start") {
    paused = data.type === "pause";
    if (data.type === "stop") stopped = true;
    return;
  }
  const { run, epochs, batch, rate } = data as {
    run: Run;
    epochs: number;
    batch: number;
    rate: number;
  };
  try {
    const params = initial(run.inputSize, run.layers),
      train = run.examples.filter((s) => s.split !== "validation"),
      valid = run.examples.filter((s) => s.split === "validation");
    postMessage({
      frame: { epoch: 0, params, ...metrics(run, params, valid) },
    });
    for (let epoch = 1; epoch <= epochs && !stopped; epoch++) {
      let loss = 0;
      for (let i = 0; i < train.length; i += batch) {
        await tick();
        while (paused && !stopped) await new Promise((r) => setTimeout(r, 30));
        if (stopped) break;
        loss += updateBatch(run, params, train.slice(i, i + batch), rate);
      }
      if (stopped) break;
      forward(run.layers, params, train[0].x);
      postMessage({
        frame: {
          epoch,
          params,
          loss: loss / train.length,
          ...metrics(run, params, valid),
        },
      });
    }
    postMessage({ done: true });
  } catch (e) {
    postMessage({ error: String(e) });
  }
};
