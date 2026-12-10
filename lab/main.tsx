import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Boxes,
  Waypoints,
  BookOpen,
  Upload,
  Download,
  FlaskConical,
  ChevronRight,
  Activity,
  Layers3,
  Braces,
  History,
  X,
  Pause,
  Play,
  Square,
  FolderOpen,
  PanelTop,
} from "lucide-react";
import Graph, { type Picked } from "./Graph";
import Inputs from "./Input";
import Train, { type Training } from "./Train";
import Kaggle, { type KaggleSession } from "./Kaggle";
import { Prediction, Inspector, Timeline } from "./Inspector";
import { forward, validate, type Frame, type Run, type Sample } from "./core";
import { download, persist, restore } from "./io";
import Landing, { useLanding } from "./Landing";
import Coach, { useCoach, CoachButton } from "./Coach";
import "./style.css";
function Modal({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: React.ReactNode;
}) {
  const d = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    d.current!.showModal();
  }, []);
  return (
    <dialog
      ref={d}
      onCancel={close}
      onClick={(e) => {
        if (e.target === d.current) close();
      }}
    >
      <div className="modal-inner">
        <div className="modalhead">
          <h2>{title}</h2>
          <button aria-label="Close dialog" onClick={close}>
            <X size={17} />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}
function Guide() {
  return (
    <div className="stack guide">
      <p>NeuralCore source code and documentation:{" "}
        <a href="https://github.com/RaveroCreates/NeuralCore" target="_blank" rel="noreferrer">
          RaveroCreates/NeuralCore
        </a>.
      </p>
      <h3>Train with Kaggle</h3>
      <p>Choose <b>Train a network → Kaggle</b> to connect your account, submit a private training job, and open the recorded epochs here.</p>
      <h3>Run the notebook manually</h3>
      <ol>
        <li>
          Download the notebook and toolkit below. Import the notebook into
          Kaggle and attach the toolkit ZIP and your labeled CSV as notebook
          inputs.
        </li>
        <li>
          Set the CSV path, target column, layer widths, and epoch count. Run
          all cells in your account.
        </li>
        <li>
          Download the generated <code>training.ncrun</code> from notebook
          output and choose <b>Open model</b> here.
        </li>
      </ol>
      <div className="inline">
        <a className="button" href="/downloads/NeuralCore.ipynb" download>
          <Download size={14} />
          Notebook
        </a>
        <a className="button" href="/downloads/neuralcore-kit.zip" download>
          Training toolkit
        </a>
      </div>
      <h3>Bring an existing model</h3>
      <p>
        Use the toolkit’s Java converter for trusted NeuralCore saves. In
        PyTorch or Keras, use the included recorder with a supported sequential
        dense model. The toolkit README includes working examples.
      </p>
      <h3>Read the network</h3>
      <p>
        Choose Signal to see the product of a weight and its source activation.
        Choose Weights to inspect the learned parameters. Select one neuron
        per layer to trace their connections in either direction. Click a
        selected neuron again or click empty graph space to clear the trace.
        Pin the current selection to follow its value as you change the input or epoch.
      </p>
      <p>
        For a labeled sample, step backward to inspect its loss gradients.
        Compare epochs to see how much a weight actually changed during
        training.
      </p>
      <small>
        Example dataset · Fisher’s Iris, UCI Machine Learning Repository.{" "}
        <a
          href="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html"
          target="_blank"
          rel="noreferrer"
        >
          Source
        </a>
      </small>
    </div>
  );
}
function App() {
  const [compute, setCompute] = useState<"browser" | "kaggle">("browser");
  const [kaggleSession, setKaggleSession] = useState<KaggleSession>();
  const [run, R] = useState<Run>(),
    [s, S] = useState<Sample>(),
    [index, I] = useState(0),
    [selections, setSelections] = useState<Picked[]>([]),
    [pinned, Pin] = useState(false),
    [step, G] = useState(0),
    [playing, PlayState] = useState(false),
    [back, B] = useState(false),
    [modal, M] = useState(""),
    [error, F] = useState(""),
    [status, Status] = useState(""),
    [refFrame, RF] = useState<Frame>(),
    [refInput, RI] = useState<Sample>(),
    [saved, Saved] = useState(false);
  const landing = useLanding();
  const coach = useCoach();
  const worker = useRef<Worker | null>(null),
    picker = useRef<HTMLInputElement>(null),
    active = useRef<Run | undefined>(undefined),
    writeChain = useRef(Promise.resolve());
  const sel = selections.at(-1);
  function clearSelection() {
    setSelections([]);
    Pin(false);
  }
  function choose(selection: Picked) {
    const existing = selections.find(p => p.layer === selection.layer);
    if (existing?.node === selection.node &&
        (selection.from === undefined || existing.from === selection.from)) {
      clearSelection();
      return;
    }
    if (pinned) {
      F("Unpin the inspector to select another neuron or connection.");
      return;
    }
    const retained = selections.filter(p => p.layer !== selection.layer).map(p => {
      // Reconcile an explicitly selected edge when its source neuron changes.
      if (p.layer === selection.layer + 1 && p.from !== undefined && p.from !== selection.node)
        return {layer: p.layer, node: p.node};
      if (p.layer === selection.layer - 1 && selection.from !== undefined && p.node !== selection.from)
        return {layer: p.layer, node: selection.from};
      return p;
    });
    setSelections([...retained, selection]);
  }
  function store(r: Run, frame?: Frame) {
    Saved(false);
    const next = writeChain.current.then(() => persist(r, frame));
    writeChain.current = next.catch((e) =>
      F("Local save failed. Export the run to keep a copy. " + e),
    );
    next.then(
      () => {
        if (active.current === r) Saved(true);
      },
      () => {},
    );
  }
  function open(r: Run, save = true) {
    validate(r);
    worker.current?.terminate();
    worker.current = null;
    Status("");
    active.current = r;
    R(r);
    S(r.examples[0] ?? { name: "Manual input", x: Array(r.inputSize).fill(0) });
    I(r.frames.length - 1);
    G(r.layers.length);
    clearSelection();
    RI(undefined);
    RF(undefined);
    B(false);
    PlayState(false);
    M("");
    F("");
    if (save) store(r);
    else Saved(true);
  }
  async function demo(name: "digits" | "iris" = "digits") {
    const res = await fetch("/" + name + ".ncrun");
    if (!res.ok) throw Error("Unable to open the example.");
    return validate(await res.json());
  }
  useEffect(() => {
    let live = true;
    (async () => {
      let savedRun;
      try {
        savedRun = await restore();
        if (savedRun) validate(savedRun);
      } catch {
        savedRun = undefined;
      }
      const r = savedRun ?? (await demo());
      if (live) open(r, !savedRun);
    })().catch((e) => F(String(e)));
    return () => {
      live = false;
      worker.current?.terminate();
    };
  }, []);
  useEffect(() => {
    if (!playing || !run) return;
    const timer = setTimeout(() => {
      const n = back ? step - 1 : step + 1;
      if (n < 0 || n > run.layers.length) PlayState(false);
      else G(n);
    }, 650);
    return () => clearTimeout(timer);
  }, [playing, step, back, run]);
  useEffect(() => {
    const listener = (e: KeyboardEvent) => {
      if (
        !run ||
        modal ||
        /INPUT|SELECT|TEXTAREA|BUTTON/.test((e.target as HTMLElement).tagName)
      )
        return;
      if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
        e.preventDefault();
        PlayState(false);
        G((n) =>
          Math.min(
            run.layers.length,
            Math.max(0, n + (e.key === "ArrowRight" ? 1 : -1)),
          ),
        );
      }
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, [run, modal]);
  useEffect(() => {
    if (!error) return;
    const t = setTimeout(() => F(""), 12000);
    return () => clearTimeout(t);
  }, [error]);
  function replace(r: Run) {
    active.current = r;
    R(r);
    store(r);
  }
  function train(config: Training) {
    worker.current?.terminate();
    const w = new Worker(new URL("./trainer.ts", import.meta.url), {
      type: "module",
    });
    worker.current = w;
    Status("Training");
    M("");
    let result = config.run;
    w.onmessage = ({ data }) => {
      if (w !== worker.current) return;
      if (data.error || data.done) {
        if (data.error) F(data.error);
        Status("");
        w.terminate();
        worker.current = null;
        return;
      }
      const frame = data.frame as Frame;
      const latest = frame.epoch > 0 ? active.current ?? result : result;
      result = { ...latest, frames: [...latest.frames, frame] };
      active.current = result;
      R(result);
      I(result.frames.length - 1);
      if (frame.epoch === 0) {
        S(result.examples[0]);
        clearSelection();
        RI(undefined);
        RF(undefined);
        G(result.layers.length);
        B(false);
        PlayState(false);
        store(result);
      } else store(result, frame);
    };
    w.onerror = (e) => {
      F(e.message);
      Status("");
      w.terminate();
      worker.current = null;
    };
    w.postMessage({ type: "start", ...config });
  }
  const frame = run?.frames[index];
  let t;
  try {
    if (run && frame && s) t = forward(run.layers, frame.params, s.x);
  } catch (e) {
    return (
      <div className="boot">
        {String(e)}{" "}
        <button onClick={() => demo().then((r) => open(r))}>
          Restore example
        </button>
      </div>
    );
  }
  const layers = run ? [run.inputSize, ...run.layers.map((l) => l.size)] : [],
    params = frame?.params.reduce(
      (s, p) => s + p.bias.length * (p.weights.length + 1),
      0,
    );
  return (
    <>
      <header>
        <div className="brand">
          <img src="/mark.svg" alt="" />
          <b>NeuralCore</b>
          <span>LAB</span>
        </div>
        <nav>
          <button
            onClick={() => {
              M("");
              landing.open();
            }}
          >
            <Waypoints size={15} />
            Overview
          </button>
          <button
            className={modal !== "guide" ? "active" : ""}
            onClick={() => M("")}
          >
            <PanelTop size={15} />
            Workspace
          </button>
          <button
            className={modal === "guide" ? "active" : ""}
            onClick={() => M("guide")}
          >
            <BookOpen size={15} />
            Field guide
          </button>
        </nav>
        <div className="header-end">
          {run && coach.done && (
            <CoachButton onClick={coach.reopen} />
          )}
          <span className="local">
            <i /> Local session
          </span>
          <button className="primary" onClick={() => M("open")}>
            <FolderOpen size={16} />
            Open model
          </button>
        </div>
      </header>
      {landing.show && (
        <Landing
          onEnterLab={() => M("")}
          onOpenModel={() => M("open")}
          onTrain={() => M("train")}
          onDismiss={landing.dismiss}
        />
      )}
      {error && (
        <div className="toast" role="alert">
          {error}
          <button aria-label="Dismiss error" onClick={() => F("")}>
            <X size={14} />
          </button>
        </div>
      )}
      {run && frame && s && t ? (
        <main>
          <div className="crumb">
            <Boxes size={13} /> Workspace <ChevronRight size={12} />{" "}
            <span>Network lab</span>
          </div>
          <div className="headline">
            <div>
              <div className="overline">
                <i /> MODEL WORKSPACE
              </div>
              <h1>
                Network lab<span>.</span>
              </h1>
              <p>
                Explore activations, trace connections, and replay training.
              </p>
            </div>
            <div className="headline-actions">
              {run.execution && <button onClick={() => M("execution")}>Java execution manifest</button>}
              <button
                onClick={() =>
                  download(run.name + ".ncrun", JSON.stringify(run))
                }
              >
                <Download size={15} />
                Export run
              </button>
              <button
                className="trainbutton"
                disabled={!!status}
                onClick={() => M("train")}
              >
                <FlaskConical size={15} />
                Train a network
              </button>
            </div>
          </div>
          <section className="modelstrip">
            <div className="modelname">
              <div className="modelicon">
                <Waypoints size={21} />
              </div>
              <div>
                <small>ACTIVE MODEL</small>
                <b>{run.name}</b>
              </div>
            </div>
            <div>
              <Layers3 />
              <span>
                <small>ARCHITECTURE</small>
                <code>{layers.join(" → ")}</code>
              </span>
            </div>
            <div>
              <Braces />
              <span>
                <small>PARAMETERS</small>
                <code>{params?.toLocaleString()}</code>
              </span>
            </div>
            <div>
              <History />
              <span>
                <small>CHECKPOINTS</small>
                <code>{run.frames.length}</code>
              </span>
            </div>
          </section>
          {!coach.done && !landing.show && (
            <Coach onClose={coach.finish} />
          )}
          {status && (
            <div className="trainingstatus">
              <Activity size={16} />
              {status} · Epoch {frame.epoch}
              <button
                onClick={() => {
                  const p = status === "Training";
                  worker.current?.postMessage({ type: p ? "pause" : "resume" });
                  Status(p ? "Paused" : "Training");
                }}
              >
                {status === "Training" ? (
                  <Pause size={14} />
                ) : (
                  <Play size={14} />
                )}{" "}
                {status === "Training" ? "Pause" : "Resume"}
              </button>
              <button
                onClick={() => worker.current?.postMessage({ type: "stop" })}
              >
                <Square size={12} /> Stop
              </button>
            </div>
          )}
          <div className="workspace">
            <Inputs
              key={run.inputSize + "-" + run.name}
              r={run}
              s={s}
              set={S}
              add={(items) => {
                replace({ ...run, examples: [...run.examples, ...items] });
                S(items[0]);
              }}
              setImage={(image) => replace({ ...run, image })}
              compare={() => RI(refInput ? undefined : s)}
              error={F}
            />
            <Graph
              key={run.name + layers.join(":")}
              r={run}
              f={frame}
              t={t}
              selections={selections}
              showAllLinks={clearSelection}
              choose={choose}
              step={step}
              setStep={(v) => {
                PlayState(false);
                G(v);
              }}
              playing={playing}
              play={() => {
                if (
                  !playing &&
                  (back ? step === 0 : step === layers.length - 1)
                )
                  G(back ? layers.length - 1 : 0);
                PlayState(!playing);
              }}
              back={back && !!s.y}
              toggleBack={() => {
                PlayState(false);
                B(!back);
                G(back ? 0 : layers.length - 1);
              }}
              target={s.y}
            />
            <aside>
              <Prediction r={run} t={t} />
              {sel ? <Inspector
                r={run}
                f={frame}
                t={t}
                s={s}
                sel={sel}
                pinned={pinned}
                pin={() => Pin(!pinned)}
                refFrame={refFrame}
                refInput={refInput}
              /> : <section className="card">
                <div className="cardhead">Inspector</div>
                <div className="cardbody subtle">Select a neuron or connection to inspect it.</div>
              </section>}
            </aside>
            <Timeline
              r={run}
              index={index}
              set={I}
              compare={() => RF(refFrame ? undefined : frame)}
              refFrame={refFrame}
            />
          </div>
          {refInput && (
            <div className="callout">
              Comparing input against {refInput.name}
              <button onClick={() => RI(undefined)}>Clear comparison</button>
            </div>
          )}
          <footer>
            <span>
              <i className="status-dot" />{" "}
              {saved ? "Saved on this device" : "Saving session…"}
            </span>
            <span>
              NeuralCore <span className="slash">/</span> Network Lab
            </span>
          </footer>
        </main>
      ) : (
        <main className="boot">Opening workspace…</main>
      )}
      {modal === "train" && run && (
        <Modal title="Train a network" close={() => M("")}>
          <div className="compute-picker" role="group" aria-label="Training location">
            <button aria-pressed={compute === "browser"} onClick={() => setCompute("browser")}>This browser</button>
            <button aria-pressed={compute === "kaggle"} onClick={() => setCompute("kaggle")}>Kaggle</button>
          </div>
          {compute === "browser" ? <Train current={run} start={train} /> :
            <Kaggle session={kaggleSession} connect={setKaggleSession} open={open} />}
        </Modal>
      )}
      {modal === "execution" && run?.execution && (
        <Modal title="Java execution manifest" close={() => M("")}>
          <div className="stack">
            <p>Recorded by the training notebook. Inspect the Kaggle logs and compare the source digest to independently verify this run.</p>
            <pre className="studio-manifest">{JSON.stringify(run.execution, null, 2)}</pre>
            <button onClick={() => download("neuralcore-execution.json", JSON.stringify(run.execution, null, 2))}>Download manifest</button>
          </div>
        </Modal>
      )}
      {modal === "guide" && (
        <Modal title="Field guide" close={() => M("")}>
          <Guide />
        </Modal>
      )}
      {modal === "open" && (
        <Modal title="Open a model" close={() => M("")}>
          <div className="stack">
            <button
              className="dropzone"
              onClick={() => picker.current?.click()}
            >
              <Upload size={25} />
              <b>Choose a .ncrun file</b>
              <span>NeuralCore, PyTorch, or Keras recording</span>
            </button>
            <button
              onClick={() =>
                demo("digits")
                  .then((r) => open(r))
                  .catch((e) => F(String(e)))
              }
            >
              <Waypoints size={16} />
              Open handwritten digits example
            </button>
            <button
              onClick={() =>
                demo("iris")
                  .then((r) => open(r))
                  .catch((e) => F(String(e)))
              }
            >
              <Waypoints size={16} />
              Open Iris example
            </button>
            <button onClick={() => M("guide")}>
              <BookOpen size={16} />
              Kaggle and model conversion guide
            </button>
          </div>
        </Modal>
      )}
      <input
        type="file"
        hidden
        ref={picker}
        accept=".ncrun,.json"
        onChange={async (e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file)
            try {
              if (file.size > 256 * 1024 ** 2)
                throw Error("File exceeds the 256 MiB import limit.");
              open(validate(JSON.parse(await file.text())));
            } catch (x) {
              F(String(x));
            }
        }}
      />
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
