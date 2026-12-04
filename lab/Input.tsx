import { useEffect, useRef, useState } from "react";
import {
  SlidersHorizontal,
  FileSpreadsheet,
  ImagePlus,
  PenLine,
  ArrowLeftRight,
} from "lucide-react";
import { imageVector, inputRows, readImage } from "./io";
import type { Run, Sample, Pixels } from "./core";
export function PixelGrid({
  v,
  m,
  signed = false,
}: {
  v: number[];
  m: Pixels;
  signed?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!,
      ctx = c.getContext("2d")!,
      d = ctx.createImageData(m.width, m.height),
      n = m.width * m.height,
      max = v.reduce((a, b) => Math.max(a, Math.abs(b)), 1e-12);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) {
        const ch = m.channels === 1 ? 0 : k,
          value = v[m.layout === "CHW" ? ch * n + i : i * m.channels + ch];
        d.data[i * 4 + k] = signed
          ? ((value < 0 ? [171, 137, 227] : [180, 230, 123])[k] *
              Math.abs(value)) /
            max
          : m.scale
            ? (value - m.offset) / m.scale
            : 0;
      }
      d.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(d, 0, 0);
  }, [v, m, signed]);
  return (
    <canvas
      ref={ref}
      className="pixels"
      width={m.width}
      height={m.height}
      aria-label={signed ? "Pixel sensitivity" : "Model input pixels"}
    />
  );
}
export function ImageSettings({
  size,
  save,
}: {
  size?: number;
  save: (m: Pixels) => void;
}) {
  const [w, W] = useState(Math.floor(Math.sqrt(size ?? 784))),
    [h, H] = useState(w),
    [c, C] = useState<1 | 3>(1),
    [scale, S] = useState(1 / 255),
    [offset, O] = useState(0),
    [layout, L] = useState<"HWC" | "CHW">("HWC");
  return (
    <div className="stack">
      <b>Image preprocessing</b>
      <div className="fields">
        {[
          ["Width", w, W],
          ["Height", h, H],
          ["Scale", scale, S],
          ["Offset", offset, O],
        ].map(([s, v, set]) => (
          <label key={String(s)}>
            {String(s)}
            <input
              type="number"
              step="any"
              value={v as number}
              onChange={(e) =>
                (set as (x: number) => void)(Number(e.target.value))
              }
            />
          </label>
        ))}
        <label>
          Channels
          <select value={c} onChange={(e) => C(+e.target.value as 1 | 3)}>
            <option value={1}>Grayscale</option>
            <option value={3}>RGB</option>
          </select>
        </label>
        <label>
          Layout
          <select
            value={layout}
            onChange={(e) => L(e.target.value as typeof layout)}
          >
            <option>HWC</option>
            <option>CHW</option>
          </select>
        </label>
      </div>
      <small>
        Pixel value = channel × scale + offset.{" "}
        {size ? "Expected " + size + " values." : ""}
      </small>
      <button
        disabled={
          !Number.isInteger(w) ||
          !Number.isInteger(h) ||
          w < 1 ||
          h < 1 ||
          w * h * c > 1000000 ||
          (!!size && w * h * c !== size)
        }
        onClick={() =>
          save({ width: w, height: h, channels: c, layout, scale, offset })
        }
      >
        Apply preprocessing
      </button>
    </div>
  );
}
export function Draw({ apply }: { apply: (c: HTMLCanvasElement) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current!.getContext("2d")!;
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, 160, 160);
  }, []);
  return (
    <div>
      <canvas
        className="draw"
        aria-label="Drawing pad"
        width="160"
        height="160"
        ref={ref}
        onPointerDown={(e) => {
          const c = e.currentTarget;
          c.setPointerCapture(e.pointerId);
          const ctx = c.getContext("2d")!,
            r = c.getBoundingClientRect();
          ctx.beginPath();
          ctx.lineWidth = 10;
          ctx.lineCap = "round";
          ctx.strokeStyle = "white";
          ctx.moveTo(
            ((e.clientX - r.left) * 160) / r.width,
            ((e.clientY - r.top) * 160) / r.height,
          );
        }}
        onPointerMove={(e) => {
          const c = e.currentTarget;
          if (!c.hasPointerCapture(e.pointerId)) return;
          const r = c.getBoundingClientRect(),
            ctx = c.getContext("2d")!;
          ctx.lineTo(
            ((e.clientX - r.left) * 160) / r.width,
            ((e.clientY - r.top) * 160) / r.height,
          );
          ctx.stroke();
        }}
        onPointerUp={() => apply(ref.current!)}
      />
      <button
        onClick={() => {
          const c = ref.current!,
            ctx = c.getContext("2d")!;
          ctx.fillStyle = "black";
          ctx.fillRect(0, 0, 160, 160);
          apply(c);
        }}
      >
        Clear drawing
      </button>
    </div>
  );
}
export default function Inputs({
  r,
  s,
  set,
  add,
  setImage,
  compare,
  error,
}: {
  r: Run;
  s: Sample;
  set: (s: Sample) => void;
  add: (s: Sample[]) => void;
  setImage: (m: Pixels) => void;
  compare: () => void;
  error: (s: string) => void;
}) {
  const csv = useRef<HTMLInputElement>(null),
    pic = useRef<HTMLInputElement>(null);
  const [config, C] = useState(false),
    [drawing, D] = useState(false),
    [offset, O] = useState(0);
  const maxV = (i: number) =>
    r.examples
      .slice(0, 300)
      .reduce(
        (m, s) => Math.max(m, Math.abs(s.x[i])),
        Math.max(1, Math.abs(s.x[i])),
      );
  return (
    <section className="card inputcard">
      <div className="cardhead">
        <span className="icon-label">
          <SlidersHorizontal size={16} />
          Input sample
        </span>
        <button
          className="icon"
          title="Compare this input"
          aria-label="Compare this input"
          onClick={compare}
        >
          <ArrowLeftRight size={15} />
        </button>
      </div>
      <div className="cardbody">
        <label className="eyebrow">
          SAMPLE
          <select
            value={r.examples.indexOf(s)}
            onChange={(e) => set(r.examples[+e.target.value])}
          >
            {r.examples.indexOf(s) < 0 && <option value={-1}>{s.name}</option>}
            {r.examples.map((item, i) => (
              <option key={i} value={i}>
                {item.name}
              </option>
            ))}
          </select>
        </label>
        <div className="minor-title">
          Input features <span className="badge">{r.inputSize}</span>
        </div>
        {r.image && <PixelGrid v={s.x} m={r.image} />}
        {s.x.slice(offset, offset + 6).map((v, k) => {
          const i = offset + k,
            max = maxV(i);
          return (
            <div className="feature" key={i}>
              <label htmlFor={"feature" + i}>
                <span className="index">x{i}</span>
                {r.features[i] ?? "Feature " + i}
              </label>
              <input
                id={"feature" + i}
                aria-label={r.features[i] ?? "Feature " + i}
                type="number"
                step="any"
                value={v}
                onChange={(e) => {
                  const x = s.x.slice();
                  x[i] = Number(e.target.value);
                  set({ ...s, name: "Edited input", x });
                }}
              />
              <div className="feature-meter">
                <i
                  style={{
                    width: Math.min(100, (Math.abs(v) / max) * 100) + "%",
                  }}
                />
              </div>
            </div>
          );
        })}
        {r.inputSize > 6 && (
          <div className="inline">
            <button
              disabled={!offset}
              onClick={() => O(Math.max(0, offset - 6))}
            >
              Prev
            </button>
            <button
              disabled={offset + 6 >= r.inputSize}
              onClick={() => O(offset + 6)}
            >
              Next features
            </button>
          </div>
        )}
        <div className="input-actions">
          <button onClick={() => csv.current?.click()}>
            <FileSpreadsheet size={14} />
            Import CSV
          </button>
          <button onClick={() => (r.image ? pic.current?.click() : C(!config))}>
            <ImagePlus size={14} />
            Image
          </button>
          {r.image && (
            <button aria-label="Draw input" onClick={() => D(!drawing)}>
              <PenLine size={14} />
            </button>
          )}
        </div>
        {config && (
          <ImageSettings
            size={r.inputSize}
            save={(m) => {
              setImage(m);
              C(false);
            }}
          />
        )}
        {drawing && r.image && (
          <Draw
            apply={(c) => set({ name: "Drawing", x: imageVector(c, r.image!) })}
          />
        )}
        <input
          hidden
          type="file"
          accept=".csv"
          ref={csv}
          onChange={async (e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f)
              try {
                add(inputRows(await f.text(), r));
              } catch (x) {
                error(String(x));
              }
          }}
        />
        <input
          hidden
          type="file"
          accept="image/*"
          ref={pic}
          onChange={async (e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f && r.image)
              try {
                set({ name: f.name, x: await readImage(f, r.image) });
              } catch (x) {
                error(String(x));
              }
          }}
        />
      </div>
    </section>
  );
}
