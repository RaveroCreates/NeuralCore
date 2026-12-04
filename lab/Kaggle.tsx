import { useEffect, useRef, useState } from "react";
import { Cloud, ExternalLink, LoaderCircle } from "lucide-react";
import { classification, rows } from "./io";
import { validate, type Run } from "./core";

type Job = { owner: string; slug: string; name: string };
export type KaggleSession = { username: string; token: string };
const jobKey = "neuralcore.kaggle.jobs.v1";
function history(): Job[] {
  try {
    const items: unknown = JSON.parse(localStorage.getItem(jobKey) || "[]");
    return Array.isArray(items)
      ? items.filter(
          (j) =>
            j &&
            typeof j.owner === "string" &&
            typeof j.slug === "string" &&
            typeof j.name === "string",
        )
      : [];
  } catch {
    return [];
  }
}
async function request(token: string, body: object, signal?: AbortSignal) {
  const res = await fetch("/api/kaggle", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: "Bearer " + token,
    },
    body: JSON.stringify(body),
    signal,
    cache: "no-store",
  });
  if (!res.ok)
    throw Error(
      (await res.json().catch(() => ({}))).error ||
        "Kaggle request failed. Try again.",
    );
  return res;
}
const states: Record<string, string> = {
  checking: "Checking status",
  queued: "Queued on Kaggle",
  running: "Training on Kaggle",
  complete: "Recording ready",
  error: "Training failed",
  cancel_requested: "Cancellation requested",
  cancel_acknowledged: "Canceled",
  new_script: "Saved without execution",
};
export default function Kaggle({
  session,
  connect,
  open,
}: {
  session?: KaggleSession;
  connect: (s?: KaggleSession) => void;
  open: (r: Run) => void;
}) {
  const [token, setToken] = useState("");
  const [jobs, setJobs] = useState(history);
  const ownJobs = jobs.filter((j) => j.owner === session?.username);
  const [slug, setSlug] = useState<string | null>(null);
  const job = slug === null ? ownJobs[0] : ownJobs.find((j) => j.slug === slug);
  const [source, setSource] = useState("example");
  const [dataset, setDataset] = useState("");
  const [path, setPath] = useState("");
  const [csv, setCsv] = useState("");
  const [columns, setColumns] = useState<string[]>([]);
  const [target, setTarget] = useState("");
  const [name, setName] = useState("Kaggle classifier");
  const [widths, setWidths] = useState("8, 4");
  const [epochs, setEpochs] = useState(20);
  const [batch, setBatch] = useState(8);
  const [rate, setRate] = useState(0.03);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [state, setState] = useState("checking");
  const [reason, setReason] = useState("");
  const [refresh, setRefresh] = useState(0);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    if (!job || !session || busy === "Submitting") return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    setState("checking");
    setReason("");
    async function poll() {
      try {
        const reply = await request(
          session!.token,
          { action: "status", owner: job!.owner, slug: job!.slug },
          controller.signal,
        );
        const result = await reply.json();
        if (controller.signal.aborted) return;
        setState(result.status);
        setReason(result.message || "");
        if (["running", "queued", "cancel_requested"].includes(result.status))
          timer = setTimeout(poll, 12000);
      } catch (e) {
        if (!controller.signal.aborted) {
          setState("unavailable");
          setReason((e as Error).message);
        }
      }
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [session, job?.slug, refresh, busy === "Submitting"]);
  async function action(label: string, work: () => Promise<void>) {
    setBusy(label);
    setError("");
    try {
      await work();
    } catch (e) {
      if (mounted.current) setError((e as Error).message);
    } finally {
      if (mounted.current) setBusy("");
    }
  }
  function selectJob(value: string) {
    setError("");
    setReason("");
    setState("checking");
    setSlug(value);
  }
  async function start() {
    const hidden = widths.trim()
      ? widths.split(",").map((v) => Number(v.trim()))
      : [];
    if (
      hidden.length > 6 ||
      hidden.some((n) => !Number.isInteger(n) || n < 1 || n > 2048)
    )
      throw Error("Use up to six widths between 1 and 2048.");
    let data = csv,
      column = target;
    if (source === "example") {
      const res = await fetch("/iris.csv");
      if (!res.ok) throw Error("The example CSV could not be loaded.");
      data =
        "sepal_length,sepal_width,petal_length,petal_width,species\n" +
        (await res.text());
      column = "species";
    }
    if (source !== "dataset") classification(data, column);
    const entry = {
      owner: session!.username,
      slug: "neuralcore-" + crypto.randomUUID(),
      name: name.trim(),
    };
    // Save the reference before submission so a lost response or navigation is recoverable.
    const updated = [entry, ...history()].slice(0, 100);
    localStorage.setItem(jobKey, JSON.stringify(updated));
    setJobs(updated);
    selectJob(entry.slug);
    const config = {
      name: entry.name,
      hidden,
      epochs,
      batch,
      rate,
      target: column,
      ...(source === "dataset"
        ? { source, dataset: dataset.trim(), path: path.trim() }
        : { source: "csv", csv: data }),
    };
    await request(session!.token, {
      action: "start",
      owner: entry.owner,
      slug: entry.slug,
      config,
    });
  }
  async function importRun() {
    const pieces: ArrayBuffer[] = [];
    let offset = 0,
      total = 0;
    do {
      const res = await request(session!.token, {
        action: "result",
        owner: job!.owner,
        slug: job!.slug,
        offset,
      });
      const size = Number(res.headers.get("X-Recording-Size"));
      if (
        !Number.isSafeInteger(size) ||
        size < 1 ||
        size > 64 * 1024 ** 2 ||
        (total && size !== total)
      )
        throw Error("Invalid recording size.");
      total = size;
      const bytes = await res.arrayBuffer();
      if (bytes.byteLength !== Math.min(1024 ** 2, total - offset))
        throw Error("Recording transfer interrupted. Try again.");
      pieces.push(bytes);
      offset += bytes.byteLength;
      if (!mounted.current) return;
    } while (offset < total);
    const run = validate(JSON.parse(await new Blob(pieces).text()));
    if (mounted.current) open(run);
  }
  const errorMessage = error && (
    <p role="alert" className="error">
      {error}
    </p>
  );
  if (!session)
    return (
      <form
        className="stack kaggle"
        onSubmit={(e) => {
          e.preventDefault();
          void action("Connecting", async () => {
            const value = token.trim();
            const res = await request(value, { action: "connect" });
            const { username } = await res.json();
            if (mounted.current) {
              connect({ username, token: value });
              setToken("");
              setSlug(null);
            }
          });
        }}
      >
        <p>
          Train with the NeuralCore Java engine on your Kaggle account. Follow
          the job here and open its checkpoints in the graph.
        </p>
        <label>
          Kaggle API token
          <input
            type="password"
            autoComplete="off"
            required
            value={token}
            onChange={(e) => setToken(e.target.value)}
            placeholder="Paste your Kaggle token"
          />
        </label>
        <small>
          Your token stays in memory for this tab and is sent to NeuralCore’s
          API to make requests to Kaggle.
        </small>
        <div className="inline">
          <button className="primary" disabled={!!busy}>
            <Cloud size={15} />
            {busy || "Connect Kaggle"}
          </button>
          <a
            href="https://www.kaggle.com/settings/api"
            target="_blank"
            rel="noreferrer"
          >
            Create a token <ExternalLink size={12} />
          </a>
        </div>
        {errorMessage}
      </form>
    );
  return (
    <div className="stack kaggle">
      <div className="kaggle-account">
        <span>
          <i className="status-dot" /> {session.username}
        </span>
        <button
          disabled={!!busy}
          onClick={() => {
            connect(undefined);
            setError("");
          }}
        >
          Disconnect
        </button>
      </div>
      {ownJobs.length > 0 && (
        <label>
          Training job
          <select
            value={job?.slug || ""}
            disabled={!!busy}
            onChange={(e) => selectJob(e.target.value)}
          >
            <option value="">New training job</option>
            {ownJobs.map((j) => (
              <option key={j.slug} value={j.slug}>
                {j.name} · {j.slug.slice(-6)}
              </option>
            ))}
          </select>
        </label>
      )}
      {job ? (
        <>
          <div className="kaggle-status" role="status">
            <Cloud size={20} />
            <div>
              <strong>
                {busy === "Submitting"
                  ? "Submitting notebook"
                  : states[state] || "Status unavailable"}
              </strong>
              <small>{job.name}</small>
            </div>
          </div>
          {reason && <p>{reason}</p>}
          <div className="inline">
            {state === "complete" && (
              <button
                className="primary"
                disabled={!!busy}
                onClick={() => void action("Opening", importRun)}
              >
                {busy === "Opening"
                  ? "Opening recording…"
                  : "Open recorded run"}
              </button>
            )}
            <button
              disabled={!!busy}
              onClick={() => {
                setError("");
                setRefresh((n) => n + 1);
              }}
            >
              Check status
            </button>
            <button disabled={!!busy} onClick={() => selectJob("")}>
              New job
            </button>
          </div>
          <small>
            You can close this dialog while Kaggle trains. Reconnect after a
            refresh to reopen jobs saved on this device.
          </small>
        </>
      ) : (
        <form
          className="stack"
          onSubmit={(e) => {
            e.preventDefault();
            void action("Submitting", start);
          }}
        >
          <label>
            Run name
            <input
              required
              maxLength={100}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <label>
            Training data
            <select
              value={source}
              onChange={(e) => {
                setSource(e.target.value);
                setTarget(e.target.value === "csv" ? columns.at(-1) || "" : "");
                setError("");
              }}
            >
              <option value="example">Iris example · 150 labeled rows</option>
              <option value="csv">Upload a labeled CSV</option>
              <option value="dataset">Attach a Kaggle dataset</option>
            </select>
          </label>
          {source === "csv" && (
            <>
              <label>
                CSV file · up to 512 KiB
                <input
                  required
                  type="file"
                  accept=".csv,text/csv"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    setCsv("");
                    setColumns([]);
                    if (file)
                      void action("Reading CSV", async () => {
                        if (file.size > 512 * 1024)
                          throw Error(
                            "Use a Kaggle dataset for files over 512 KiB.",
                          );
                        const data = await file.text(),
                          { header } = rows(data);
                        setCsv(data);
                        setColumns(header);
                        setTarget(header.at(-1) || "");
                      });
                  }}
                />
              </label>
              {columns.length > 0 && (
                <label>
                  Target column
                  <select
                    value={target}
                    onChange={(e) => setTarget(e.target.value)}
                  >
                    {columns.map((c) => (
                      <option key={c}>{c}</option>
                    ))}
                  </select>
                </label>
              )}
            </>
          )}
          {source === "dataset" && (
            <>
              <label>
                Kaggle dataset
                <input
                  required
                  placeholder="owner/dataset-slug"
                  pattern="[A-Za-z0-9_\-]+/[A-Za-z0-9_\-]+"
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                />
              </label>
              <label>
                CSV path inside dataset
                <input
                  placeholder="Optional for datasets with one CSV"
                  value={path}
                  onChange={(e) => setPath(e.target.value)}
                />
              </label>
              <label>
                Target column
                <input
                  placeholder="Defaults to the last column"
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                />
              </label>
            </>
          )}
          <label>
            Hidden layer widths
            <input value={widths} onChange={(e) => setWidths(e.target.value)} />
          </label>
          <div className="fields">
            <label>
              Epochs
              <input
                required
                type="number"
                min={1}
                max={1000}
                value={epochs}
                onChange={(e) => setEpochs(+e.target.value)}
              />
            </label>
            <label>
              Batch size
              <input
                required
                type="number"
                min={1}
                max={4096}
                value={batch}
                onChange={(e) => setBatch(+e.target.value)}
              />
            </label>
            <label>
              Learning rate
              <input
                required
                type="number"
                min={0.00000001}
                max={1}
                step="any"
                value={rate}
                onChange={(e) => setRate(+e.target.value)}
              />
            </label>
          </div>
          <p className="subtle">
            This creates a private CPU notebook on your Kaggle account using the
            selected data. The classifier uses ReLU hidden layers and softmax
            output, and records every epoch.
          </p>
          <button
            className="primary"
            disabled={!!busy || (source === "csv" && !csv)}
          >
            <Cloud size={15} />
            Start on Kaggle
          </button>
        </form>
      )}
      {busy && (
        <small role="status">
          <LoaderCircle size={12} /> {busy}…
        </small>
      )}
      {errorMessage}
    </div>
  );
}
