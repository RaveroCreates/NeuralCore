import { useMemo, useState } from "react";
import { Crosshair, Pin, ScanEye, ChartNoAxesCombined } from "lucide-react";
import type { Frame, Run, Sample, Trace } from "./core";
import { forward, backward, sensitivity, argmax } from "./core";
import { fmt, id } from "./Graph";
import type { Picked } from "./Graph";
import { PixelGrid } from "./Input";
export function Prediction({ r, t }: { r: Run; t: Trace }) {
  const out = t.output,
    best = argmax(out),
    prob = ["sigmoid", "softmax"].includes(r.layers.at(-1)!.activation),
    rows = out
      .map((v, i) => ({ v, i }))
      .sort((a, b) => b.v - a.v)
      .slice(0, 5);
  return (
    <section className="card">
      <div className="cardhead">
        <span className="icon-label">
          <ScanEye size={16} />
          Prediction
        </span>
        <span className="status-dot" />
      </div>
      <div className="cardbody">
        <div className="eyebrow">MODEL OUTPUT</div>
        <div className="prediction-name">
          {r.labels[best] ?? "Output " + best}
        </div>
        {rows.map(({ v, i }) => (
          <div key={i} className={"prob " + (best === i ? "winner" : "")}>
            <div>
              <span>{r.labels[i] ?? "y" + i}</span>
              <b>{prob ? (v * 100).toFixed(1) + "%" : fmt(v)}</b>
            </div>
            <div className="bar">
              <i
                style={{
                  width:
                    Math.min(
                      100,
                      Math.abs(v) *
                        (prob
                          ? 100
                          : 100 /
                            Math.max(1, ...rows.map((e) => Math.abs(e.v)))),
                    ) + "%",
                }}
              />
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
export function Inspector({
  r,
  f,
  t,
  s,
  sel,
  pin,
  pinned,
  refFrame,
  refInput,
}: {
  r: Run;
  f: Frame;
  t: Trace;
  s: Sample;
  sel: Picked;
  pin: () => void;
  pinned: boolean;
  refFrame?: Frame;
  refInput?: Sample;
}) {
  const { layer: l, node: j, from: i } = sel,
    p = f.params[l - 1],
    a = t.a[l][j],
    b = useMemo(
      () => (s.y ? backward(r, f.params, t, s.y) : undefined),
      [r, f, t, s],
    ),
    contrib = l
      ? p.weights.map((row, k) => ({ k, v: row[j] * t.a[l - 1][k] }))
      : [];
  const [showRanking, setShowRanking] = useState(false);
  const rank = useMemo(
    () =>
      l > 1 && showRanking
        ? r.examples
            .slice()
            .map((e) => ({
              name: e.name,
              a: forward(r.layers, f.params, e.x).a[l][j],
            }))
            .sort((a, b) => b.a - a.a)
            .slice(0, 3)
        : [],
    [r.examples, r.layers, f, l, j, showRanking],
  );
  const ref =
    refFrame || refInput
      ? forward(r.layers, (refFrame ?? f).params, (refInput ?? s).x)
      : undefined;
  const selected = i !== undefined ? contrib[i].v : a,
    refValue =
      ref &&
      (i !== undefined
        ? (refFrame ?? f).params[l - 1].weights[i][j] * ref.a[l - 1][i]
        : ref.a[l][j]);
  const rows: [string, number | undefined][] =
    i !== undefined
      ? [
          ["Source activation", t.a[l - 1][i]],
          ["Weight", p.weights[i][j]],
          ["Contribution", selected],
          ["Sample ∂loss/∂weight", b && b.delta[l - 1][j] * t.a[l - 1][i]],
        ]
      : l
        ? [
            ["Weighted sum + bias", t.z[l - 1][j]],
            ["Bias", p.bias[j]],
            ["Activation", a],
            ["Sample ∂loss/∂z", b?.delta[l - 1][j]],
          ]
        : [
            ["Input value", a],
            ["Sample ∂loss/∂input", b?.inputGradient[j]],
          ];
  return (
    <section className="card">
      <div className="cardhead">
        <span className="icon-label">
          <Crosshair size={16} />
          Inspector
        </span>
        <button
          className={"icon " + (pinned ? "selected" : "")}
          aria-label={pinned ? "Unpin selection" : "Pin selection"}
          onClick={pin}
        >
          <Pin size={14} />
        </button>
      </div>
      <div className="cardbody">
        <div className="inspector-heading">
          <b>{i === undefined ? "Neuron " + j : "Connection"}</b>
          <code>{id(l, j)}</code>
        </div>
        <small>
          {i !== undefined
            ? id(l - 1, i) + " → " + id(l, j)
            : l
              ? r.layers[l - 1].activation + " activation"
              : (r.features[j] ?? "Input feature")}
        </small>
        <div className="values">
          {rows.map(([k, v]) => (
            <div key={k}>
              <span>{k}</span>
              <code>{fmt(v)}</code>
            </div>
          ))}
        </div>
        {i !== undefined && (
          <p className="formula">
            {fmt(t.a[l - 1][i])} × {fmt(p.weights[i][j])} = {fmt(selected)}
          </p>
        )}
        {ref && (
          <div className="compare">
            <b>Comparison</b>
            <div className="values">
              <div>
                <span>Reference</span>
                <code>{fmt(refValue)}</code>
              </div>
              <div>
                <span>Current</span>
                <code>{fmt(selected)}</code>
              </div>
              {refFrame && i !== undefined && (
                <div>
                  <span>Recorded Δweight</span>
                  <code>
                    {fmt(
                      p.weights[i][j] - refFrame.params[l - 1].weights[i][j],
                    )}
                  </code>
                </div>
              )}
            </div>
          </div>
        )}
        {l > 0 && (
          <details>
            <summary>Incoming contributions</summary>
            {[
              ...contrib
                .filter((e) => e.v > 0)
                .sort((a, b) => b.v - a.v)
                .slice(0, 3),
              ...contrib
                .filter((e) => e.v < 0)
                .sort((a, b) => a.v - b.v)
                .slice(0, 3),
            ].map((e) => (
              <div className="value-line" key={e.k}>
                <code>{id(l - 1, e.k)}</code>
                <code>{fmt(e.v)}</code>
              </div>
            ))}
          </details>
        )}
        {l > 1 && r.examples.length > 0 && (
          <details onToggle={(e) => setShowRanking(e.currentTarget.open)}>
            <summary>Top activating samples</summary>
            {rank.map((e, i) => (
              <div className="value-line" key={i}>
                {e.name}
                <code>{fmt(e.a)}</code>
              </div>
            ))}
          </details>
        )}
        {r.image && (
          <details>
            <summary>Pixel sensitivity</summary>
            <small>∂ selected neuron activation / ∂ model input</small>
            <PixelGrid
              v={sensitivity(r, f.params, t, l, j)}
              m={r.image}
              signed
            />
          </details>
        )}
      </div>
    </section>
  );
}
export function Timeline({
  r,
  index,
  set,
  compare,
  refFrame,
}: {
  r: Run;
  index: number;
  set: (i: number) => void;
  compare: () => void;
  refFrame?: Frame;
}) {
  const frames = r.frames,
    frame = frames[index],
    n = frames.length,
    w = 730,
    h = 96,
    pad = 6;
  const [min, max] = frames.reduce(
    ([lo, hi], f) => [
      Math.min(lo, f.loss ?? Infinity, f.valLoss ?? Infinity),
      Math.max(hi, f.loss ?? -Infinity, f.valLoss ?? -Infinity),
    ],
    [Infinity, -Infinity],
  );
  const x = (i: number) => pad + (i * (w - pad * 2)) / Math.max(1, n - 1),
    y = (v: number) =>
      h - pad - ((v - min) * (h - 2 * pad)) / Math.max(max - min, 0.000001);
  const line = (key: "loss" | "valLoss") =>
    frames
      .map((f, i) => (f[key] === undefined ? "" : x(i) + "," + y(f[key]!)))
      .filter(Boolean)
      .join(" ");
  return (
    <section className="card timeline">
      <div className="cardhead">
        <span className="icon-label">
          <ChartNoAxesCombined size={17} />
          Training history
        </span>
        <div className="inline">
          <span className="legend">
            <span>
              <i className="pos" /> Training loss
            </span>
            <span>
              <i className="neg" /> Validation loss
            </span>
          </span>
          <button disabled={n < 2} onClick={compare}>
            {refFrame ? "Clear epoch " + refFrame.epoch : "Compare epoch"}
          </button>
        </div>
      </div>
      <div className="historybody">
        <div className="chart">
          <svg
            viewBox={"0 0 " + w + " " + h}
            preserveAspectRatio="none"
            onClick={(e) => {
              const box = e.currentTarget.getBoundingClientRect();
              set(
                Math.min(
                  n - 1,
                  Math.max(
                    0,
                    Math.round(((e.clientX - box.left) / box.width) * (n - 1)),
                  ),
                ),
              );
            }}
            aria-label="Loss history"
          >
            <defs>
              <linearGradient id="fill" x1="0" x2="0" y1="0" y2="1">
                <stop offset="0" stopColor="#bce881" stopOpacity=".17" />
                <stop offset="1" stopColor="#bce881" stopOpacity="0" />
              </linearGradient>
            </defs>
            {[0.15, 0.5, 0.85].map((k) => (
              <line
                key={k}
                x1="0"
                x2={w}
                y1={h * k}
                y2={h * k}
                stroke="#33373a"
                strokeDasharray="3 5"
              />
            ))}
            {line("loss") && (
              <polygon
                points={"0," + h + " " + line("loss") + " " + w + "," + h}
                fill="url(#fill)"
              />
            )}
            <polyline
              points={line("loss")}
              stroke="#b8e97b"
              fill="none"
              strokeWidth="2"
            />
            <polyline
              points={line("valLoss")}
              stroke="#b19dd5"
              fill="none"
              strokeWidth="1.6"
              strokeDasharray="4 3"
            />
            <line
              x1={x(index)}
              x2={x(index)}
              y1="0"
              y2={h}
              stroke="#d9e9c0"
              strokeDasharray="3 3"
            />
          </svg>
          <input
            aria-label="Epoch timeline"
            type="range"
            min="0"
            max={n - 1}
            value={index}
            onChange={(e) => set(+e.target.value)}
          />
          <div className="chartaxis">
            <span>Epoch {frames[0].epoch}</span>
            <span>{frames.at(-1)!.epoch}</span>
          </div>
        </div>
        <div className="epochstats">
          <div>
            <small>SELECTED EPOCH</small>
            <b>
              {frame.epoch} <em>/ {frames.at(-1)!.epoch}</em>
            </b>
          </div>
          <div>
            <small>TRAINING LOSS</small>
            <code>{fmt(frame.loss, 4)}</code>
          </div>
          <div>
            <small>VALIDATION ACC.</small>
            <code>
              {frame.accuracy === undefined
                ? "—"
                : (frame.accuracy * 100).toFixed(1) + "%"}
            </code>
          </div>
        </div>
      </div>
    </section>
  );
}
