import Papa from "papaparse";
import type { Run, Sample, Pixels, Frame } from "./core";
export function rows(csv: string) {
  const p = Papa.parse<string[]>(csv.trim(), { skipEmptyLines: "greedy" });
  if (p.errors.length) throw Error(p.errors[0].message);
  if (
    p.data.length < 2 ||
    p.data.some((row) => row.length !== p.data[0].length)
  )
    throw Error("CSV needs a header and equally sized data rows.");
  const [header, ...data] = p.data;
  return { header: header.map((s) => s.trim()), data };
}
export function numeric(s: string) {
  if (!s.trim() || !Number.isFinite(Number(s)))
    throw Error("Expected a numeric feature, received “" + s + "”.");
  return Number(s);
}
export function classification(csv: string, target: string) {
  const { header, data } = rows(csv),
    col = header.indexOf(target);
  if (col < 0 || header.length < 2)
    throw Error("Choose a target column and at least one feature.");
  const labels = [...new Set(data.map((r) => r[col]))];
  if (labels.includes("") || labels.length < 2)
    throw Error("Supply at least two labeled classes.");
  return {
    features: header.filter((_, i) => i !== col),
    labels,
    examples: data.map((r, i) => ({
      name: "Row " + (i + 1),
      x: r.filter((_, j) => j !== col).map(numeric),
      y: labels.map((c) => Number(r[col] === c)),
    })),
  };
}
export function inputRows(csv: string, r: Run): Sample[] {
  const { header, data } = rows(csv);
  const names = r.features.length
    ? r.features
    : header.filter((k) => !["label", "name", "target"].includes(k));
  if (names.length !== r.inputSize || names.some((k) => !header.includes(k)))
    throw Error("CSV columns must match the model input features.");
  const labelCol = header.findIndex(
    (k) => ["label", "target"].includes(k) && !names.includes(k),
  );
  return data.map((row, i) => {
    const label = row[labelCol];
    return {
      name: row[header.indexOf("name")] || "Row " + (i + 1),
      x: names.map((k) => numeric(row[header.indexOf(k)])),
      y: r.labels.includes(label)
        ? r.labels.map((k) => Number(k === label))
        : undefined,
    };
  });
}
export function imageVector(source: CanvasImageSource, m: Pixels) {
  const c = document.createElement("canvas");
  c.width = m.width;
  c.height = m.height;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(source, 0, 0, c.width, c.height);
  const d = ctx.getImageData(0, 0, c.width, c.height).data,
    n = m.width * m.height,
    out = Array(n * m.channels);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < m.channels; k++) {
      const raw =
        m.channels === 1
          ? Math.round(
              0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2],
            )
          : d[i * 4 + k];
      out[m.layout === "CHW" ? k * n + i : i * m.channels + k] =
        raw * m.scale + m.offset;
    }
  return out as number[];
}
export async function readImage(f: File, m: Pixels) {
  const b = await createImageBitmap(f);
  try {
    return imageVector(b, m);
  } finally {
    b.close();
  }
}
export function download(name: string, body: string) {
  const url = URL.createObjectURL(
    new Blob([body], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
let pending: Promise<IDBDatabase> | undefined;
function db() {
  return (pending ??= new Promise<IDBDatabase>((res, rej) => {
    const req = indexedDB.open("neuralcore-lab-v1", 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore("meta");
      req.result.createObjectStore("frames");
    };
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  }));
}
export async function persist(run: Run, append?: Frame) {
  const d = await db();
  await new Promise<void>((res, rej) => {
    const t = d.transaction(["meta", "frames"], "readwrite");
    const f = t.objectStore("frames");
    if (append) f.put(append, append.epoch);
    else {
      f.clear();
      for (const frame of run.frames) f.put(frame, frame.epoch);
      t.objectStore("meta").put({ ...run, frames: [] }, "active");
    }
    t.oncomplete = () => res();
    t.onabort = t.onerror = () => rej(t.error);
  });
}
export async function restore(): Promise<Run | undefined> {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(["meta", "frames"]);
    const m = t.objectStore("meta").get("active"),
      f = t.objectStore("frames").getAll();
    t.oncomplete = () =>
      res(m.result ? { ...m.result, frames: f.result } : undefined);
    t.onerror = () => rej(t.error);
  });
}
