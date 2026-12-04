import { useRef, useState } from "react";
import { Activity, FolderOpen, FileSpreadsheet } from "lucide-react";
import { classification, readImage, rows } from "./io";
import { frameBytes, maxBytes } from "./core";
import type { Run, Layer, Loss, Pixels, Activation } from "./core";
import { ImageSettings } from "./Input";
export type Training = {
  run: Run;
  epochs: number;
  batch: number;
  rate: number;
};
export default function Train({
  current,
  start,
}: {
  current: Run;
  start: (s: Training) => void;
}) {
  const [name, N] = useState(current.name + " · training"),
    [arch, A] = useState("6:relu, 4:sigmoid"),
    [loss, L] = useState<Loss>(current.loss),
    [epochs, E] = useState(30),
    [rate, R] = useState(0.03),
    [batch, B] = useState(8),
    [data, D] = useState(current),
    [csv, C] = useState(""),
    [target, T] = useState(""),
    [err, F] = useState(""),
    [image, I] = useState<Pixels>(),
    [images, U] = useState(false),
    [loading, Q] = useState(false);
  const folder = useRef<HTMLInputElement>(null);
  function layers(): Layer[] {
    const hidden = arch.trim()
      ? arch.split(",").map((s) => {
          const [n, a] = s.trim().split(":");
          if (
            !Number.isInteger(+n) ||
            +n < 1 ||
            +n > 2048 ||
            !["relu", "sigmoid", "leaky_relu", "linear"].includes(a)
          )
            throw Error(
              "Use width:activation, for example 12:relu, 6:sigmoid. Maximum width is 2048.",
            );
          return { size: +n, activation: a as Activation };
        })
      : [];
    return [
      ...hidden,
      {
        size: data.layers.at(-1)!.size,
        activation:
          loss === "cross_entropy"
            ? "softmax"
            : loss === "binary_cross_entropy"
              ? "sigmoid"
              : "linear",
      },
    ];
  }
  function dataset(d: ReturnType<typeof classification>, img?: Pixels) {
    D({
      ...current,
      ...d,
      image: img,
      inputSize: d.examples[0].x.length,
      layers: [{ size: d.labels.length, activation: "softmax" }],
    });
    F("");
  }
  let bytes = 0;
  try {
    bytes = frameBytes(data.inputSize, layers());
  } catch {}
  function train() {
    try {
      if (
        !name.trim() ||
        !Number.isInteger(epochs) ||
        epochs < 1 ||
        epochs > 10000 ||
        !Number.isInteger(batch) ||
        batch < 1 ||
        !Number.isFinite(rate) ||
        rate <= 0
      )
        throw Error(
          "Enter a name, positive learning rate, batch size and 1–10,000 epochs.",
        );
      const labeled = data.examples.filter((s) => s.y);
      if (!labeled.length) throw Error("Import labeled training data first.");
      const examples = labeled.map(
        (s, i) =>
          ({
            ...s,
            split:
              s.split ??
              (labeled.length >= 10 && i % 5 === 0 ? "validation" : "train"),
          }) as typeof s,
      );
      if (!examples.some((s) => s.split === "train"))
        throw Error("At least one training row is required.");
      if (bytes * (epochs + 1) > maxBytes)
        throw Error("Shorten the run to fit the recording budget.");
      start({
        run: {
          version: 1,
          name,
          inputSize: data.inputSize,
          features: data.features,
          labels: data.labels,
          examples,
          image: data.image,
          layers: layers(),
          loss,
          frames: [],
        },
        epochs,
        batch,
        rate,
      });
    } catch (e) {
      F(String(e));
    }
  }
  return (
    <div className="stack">
      <label>
        Run name
        <input value={name} onChange={(e) => N(e.target.value)} />
      </label>
      <div className="callout">
        <Activity size={17} />
        {data.examples.length} examples · {data.inputSize} inputs ·{" "}
        {data.layers.at(-1)!.size} outputs
      </div>
      <div className="inline">
        <label className="button">
          <FileSpreadsheet size={15} />
          Labeled CSV
          <input
            hidden
            type="file"
            accept=".csv"
            onChange={async (e) => {
              try {
                const text = await e.target.files![0].text(),
                  h = rows(text).header;
                C(text);
                T(h.at(-1)!);
                dataset(classification(text, h.at(-1)!));
              } catch (x) {
                F(String(x));
              }
            }}
          />
        </label>
        <button onClick={() => U(!images)}>
          <FolderOpen size={15} />
          Image folders
        </button>
      </div>
      {csv && (
        <label>
          Target column
          <select
            value={target}
            onChange={(e) => {
              T(e.target.value);
              try {
                dataset(classification(csv, e.target.value));
              } catch (x) {
                F(String(x));
              }
            }}
          >
            {rows(csv).header.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
      )}
      {images && (
        <>
          <ImageSettings
            save={(m) => {
              I(m);
              folder.current?.click();
            }}
          />
          <input
            hidden
            type="file"
            multiple
            {...{ webkitdirectory: "" }}
            ref={folder}
            onChange={async (e) => {
              if (!image) return;
              Q(true);
              try {
                const files = Array.from(e.target.files ?? []).filter((f) =>
                    /\.(png|jpe?g|webp)$/i.test(f.name),
                  ),
                  classes = files.map(
                    (f) => f.webkitRelativePath.split("/").at(-2)!,
                  ),
                  labels = [...new Set(classes)];
                if (labels.length < 2)
                  throw Error(
                    "Choose a parent folder containing at least two class folders.",
                  );
                const examples = [];
                for (const [i, f] of files.entries())
                  examples.push({
                    name: f.name,
                    x: await readImage(f, image),
                    y: labels.map((k) => Number(k === classes[i])),
                  });
                dataset({ examples, labels, features: [] }, image);
                C("");
              } catch (x) {
                F(String(x));
              } finally {
                Q(false);
              }
            }}
          />
        </>
      )}
      <label>
        Hidden layers
        <input value={arch} onChange={(e) => A(e.target.value)} />
        <small>width:activation · relu, leaky_relu, sigmoid, linear</small>
      </label>
      <label>
        Loss function
        <select value={loss} onChange={(e) => L(e.target.value as Loss)}>
          <option value="cross_entropy">Cross entropy + softmax</option>
          <option value="binary_cross_entropy">
            Binary cross entropy + sigmoid
          </option>
          <option value="mse">Mean squared error + linear</option>
        </select>
      </label>
      <div className="fields">
        {[
          ["Epochs", epochs, E],
          ["Batch size", batch, B],
          ["Learning rate", rate, R],
        ].map(([s, v, set]) => (
          <label key={String(s)}>
            {String(s)}
            <input
              type="number"
              min="0"
              step="any"
              value={v as number}
              onChange={(e) => (set as (x: number) => void)(+e.target.value)}
            />
          </label>
        ))}
      </div>
      <small>
        Estimated recording {(((epochs + 1) * bytes) / 1048576).toFixed(2)} MiB
        / 64 MiB
      </small>
      {(epochs + 1) * bytes > maxBytes && (
        <button
          onClick={() => E(Math.max(1, Math.floor(maxBytes / bytes) - 1))}
        >
          Use a shorter run
        </button>
      )}
      {err && <p role="alert">{err}</p>}
      <button className="primary" disabled={loading} onClick={train}>
        {loading ? "Reading images…" : "Start training"}
      </button>
    </div>
  );
}
