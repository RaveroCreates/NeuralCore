import { useState } from "react";
import {
  Activity,
  Waypoints,
  ChevronLeft,
  ChevronRight,
  Play,
  Pause,
  Search,
  Table2,
  CornerDownRight,
  Maximize2,
} from "lucide-react";
import type { Run, Frame, Trace } from "./core";
import { backward } from "./core";
export type Picked = { layer: number; node: number; from?: number };
export const fmt = (v: number | undefined, digits = 3) =>
  v === undefined
    ? "—"
    : Math.abs(v) > 9999 || (v !== 0 && Math.abs(v) < 0.001)
      ? v.toExponential(2)
      : v.toFixed(digits);
export const layerName = (l: number, n: number) =>
  l === 0 ? "Input" : l === n ? "Output" : "Hidden " + l;
export const id = (l: number, i: number) => "L" + l + " · N" + i;
type Props = {
  r: Run;
  f: Frame;
  t: Trace;
  selections: Picked[];
  showAllLinks: () => void;
  choose: (s: Picked) => void;
  step: number;
  setStep: (s: number) => void;
  playing: boolean;
  play: () => void;
  back: boolean;
  toggleBack: () => void;
  target?: number[];
};
export default function Graph({
  r,
  f,
  t,
  selections,
  showAllLinks,
  choose,
  step,
  setStep,
  playing,
  play,
  back,
  toggleBack,
  target,
}: Props) {
  const [mode, setMode] = useState("Signal"),
    [table, showTable] = useState(false),
    [search, showSearch] = useState(false),
    [query, setQuery] = useState(""),
    [zoom, setZoom] = useState(false);
  const [sort, setSort] = useState<"magnitude" | "value" | "source" | "target">(
      "magnitude",
    ),
    [ascending, setAscending] = useState(false),
    [page, setPage] = useState(0),
    [tableLayer, setTableLayer] = useState(1);
  const sizes = t.a.map((a) => a.length);
  const byLayer = new Map(selections.map(pick => [pick.layer, pick]));
  const linkCount = sizes.slice(1).reduce((count, n, l) => count + sizes[l] * n, 0);
  const compact = linkCount > 4000 || Math.max(...sizes) > 24;
  const positions = sizes.map((n, l) => {
      // Keep normal hidden/output layers readable; summarise only genuinely wide layers.
      const count = compact && n > 24 ? 5 : n;
      const base = Array.from({length: count}, (_, i) => i);
      const selectedNode = byLayer.get(l)?.node ?? byLayer.get(l + 1)?.from;
      if (count < n && selectedNode !== undefined && !base.includes(selectedNode))
        base[base.length - 1] = selectedNode;
      return base;
    });
  const width = Math.max(580, 144 * sizes.length),
    height = Math.max(290, 80 + 34 * (Math.max(...positions.map(nodes => nodes.length)) - 1)),
    x = (l: number) => 52 + (l * (width - 104)) / (sizes.length - 1),
    y = (l: number, i: number) =>
      height / 2 + 3 +
      (positions[l].indexOf(i) - (positions[l].length - 1) / 2) *
        Math.min(41, (height - 88) / Math.max(1, positions[l].length - 1));
  const reverse = back && target ? backward(r, f.params, t, target) : undefined;
  const edgeValue = (k: number, i: number, j: number) =>
    f.params[k].weights[i][j] *
    (mode === "Weights" ? 1 : reverse ? reverse.delta[k][j] : t.a[k][i]);
  const edges = positions
    .slice(1)
    .flatMap((group, k) => {
      const left = byLayer.get(k);
      const right = byLayer.get(k + 1);
      // A selected edge focuses its own gap. A selected neuron traces both sides.
      const source = right?.from ?? (left?.from === undefined || right ? left?.node : undefined);
      const target = right?.node;
      const tracing = source !== undefined || target !== undefined;
      return group.flatMap((j) =>
        positions[k].map((i) => {
          const focused = tracing && (source === undefined || source === i) && (target === undefined || target === j);
          return { l: k + 1, i, j, v: edgeValue(k, i, j), focused, muted: tracing && !focused };
        }),
      );
    });
  const max = edges.reduce((m, e) => Math.max(m, Math.abs(e.v)), 0.00001);
  // Paint focused paths last within their own gap so crossing lines stay legible.
  if (selections.length) edges.sort((a, b) => a.l - b.l || Number(a.focused) - Number(b.focused));
  const active = (l: number) => (back ? l >= step : l <= step);
  const distributions = t.a.map((values) => {
    if (values.length <= 9) return null;
    const lo = values.reduce((a, b) => Math.min(a, b)),
      hi = values.reduce((a, b) => Math.max(a, b));
    const bins = Array<number>(10).fill(0);
    for (const v of values)
      bins[
        Math.min(9, Math.floor(((v - lo) / Math.max(hi - lo, 1e-30)) * 10))
      ]++;
    return { lo, hi, bins };
  });
  const find = () => {
    const m = query.trim().match(/^(?:L)?(\d+)\s*[:., /-]\s*(?:N)?(\d+)$/i);
    if (m && sizes[+m[1]] > +m[2]) {
      choose({ layer: +m[1], node: +m[2] });
      showSearch(false);
    } else setQuery("Use layer:neuron, e.g. 1:0");
  };
  const all = table
    ? f.params[tableLayer - 1].weights
        .flatMap((row, i) =>
          row.map((w, j) => ({
            i,
            j,
            w,
            value: edgeValue(tableLayer - 1, i, j),
          })),
        )
        .sort(
          (a, b) =>
            (ascending ? 1 : -1) *
            (sort === "source"
              ? a.i - b.i
              : sort === "target"
                ? a.j - b.j
                : sort === "value"
                  ? a.value - b.value
                  : Math.abs(a.value) - Math.abs(b.value)),
        )
    : [];
  return (
    <section className={"card graph " + (zoom ? "expanded" : "")}>
      <div className="cardhead">
        <span className="icon-label">
          <Waypoints size={17} />
          Network topology
        </span>
        <div className="tools">
          <button aria-label="Find neuron" onClick={() => showSearch(!search)}>
            <Search size={15} />
          </button>
          <button
            aria-label="Toggle connection table"
            aria-pressed={table}
            onClick={() => showTable(!table)}
          >
            <Table2 size={15} />
          </button>
          <button aria-label="Expand graph" onClick={() => setZoom(!zoom)}>
            <Maximize2 size={15} />
          </button>
        </div>
      </div>
      <div className="graphbar">
        <div className="seg">
          {["Signal", "Weights"].map((s) => (
            <button
              key={s}
              className={mode === s ? "on" : ""}
              onClick={() => setMode(s)}
            >
              {s === "Signal" ? (
                <Activity size={13} />
              ) : (
                <Waypoints size={13} />
              )}{" "}
              {s}
            </button>
          ))}
        </div>
        {selections.length > 0 ? (
          <button className="show-links" onClick={showAllLinks}>Show all links</button>
        ) : (
          <span className="mono subtle">{edges.length} visible links</span>
        )}
      </div>
      {search && (
        <form
          className="inline"
          onSubmit={(e) => {
            e.preventDefault();
            find();
          }}
        >
          <input
            autoFocus
            aria-label="Layer and neuron"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Layer:neuron, e.g. 1:0"
          />
          <button>Find</button>
        </form>
      )}
      {table ? (
        <div className="table-scroll">
          <div className="inline">
            <select
              aria-label="Connection layer"
              value={tableLayer}
              onChange={(e) => {
                setTableLayer(+e.target.value);
                setPage(0);
              }}
            >
              {r.layers.map((_, l) => (
                <option key={l} value={l + 1}>
                  Into {layerName(l + 1, r.layers.length)}
                </option>
              ))}
            </select>
            <select
              aria-label="Sort connections"
              value={sort}
              onChange={(e) => {
                setSort(e.target.value as typeof sort);
                setPage(0);
              }}
            >
              {["magnitude", "value", "source", "target"].map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
            <button onClick={() => setAscending(!ascending)}>
              {ascending ? "↑" : "↓"}
            </button>
          </div>
          <table>
            <thead>
              <tr>
                <th>From</th>
                <th>To</th>
                <th>Weight</th>
                <th>{mode}</th>
              </tr>
            </thead>
            <tbody>
              {all.slice(page * 50, page * 50 + 50).map((e) => (
                <tr
                  key={e.i + ":" + e.j}
                  onClick={() =>
                    choose({ layer: tableLayer, node: e.j, from: e.i })
                  }
                >
                  <td>
                    <button>{e.i}</button>
                  </td>
                  <td>{e.j}</td>
                  <td>{fmt(e.w)}</td>
                  <td>{fmt(e.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="inline">
            <button disabled={!page} onClick={() => setPage(page - 1)}>
              Previous
            </button>
            <span>
              {page + 1} / {Math.ceil(all.length / 50)}
            </span>
            <button
              disabled={(page + 1) * 50 >= all.length}
              onClick={() => setPage(page + 1)}
            >
              Next
            </button>
          </div>
        </div>
      ) : (
        <div className="plot"
          onClick={event => {
            if (!(event.target as Element).closest(".node, .edge")) showAllLinks();
          }}
          onKeyDown={event => { if (event.key === "Escape") showAllLinks(); }}
          style={height > 290 ? {maxHeight: "min(65vh, 620px)", overflow: "auto"} : undefined}>
          <svg
            viewBox={"0 0 " + width + " " + height}
            role="group"
            aria-label="Interactive network topology"
            style={{ minWidth: sizes.length > 5 || height > 290 ? width : undefined, height: height > 290 ? height : undefined }}
          >
            {sizes.map((n, l) => (
              <g key={l}>
                <text x={x(l)} y={20} className="layertext">
                  {layerName(l, r.layers.length)}
                </text>
                <text x={x(l)} y={height - 9} className="axistext">
                  {positions[l].length < n ? positions[l].length + " of " + n : n + " " + (l ? "units" : "features")}
                </text>
                {n > 9 && (
                  <title>
                    {"Activation range " +
                      fmt(t.a[l].reduce((a, b) => Math.min(a, b), Infinity)) +
                      " to " +
                      fmt(t.a[l].reduce((a, b) => Math.max(a, b), -Infinity))}
                  </title>
                )}
              </g>
            ))}
            {edges.map((e) => {
              const { muted } = e;
              const strength = Math.sqrt(Math.abs(e.v) / max);
              const col = e.v < 0 ? "#b99be9" : "#b3df78";
              const strengthOpacity = e.focused
                ? 0.44 + strength * 0.20
                : 0.15 + strength * 0.17;
              const opacity = muted ? 0.07 : strengthOpacity * (active(e.l) ? 1 : 0.5);
              const strokeWidth = muted ? 0.7 : (e.focused ? 0.95 : 0.7) + strength * 0.65;
              const path =
                "M " +
                x(e.l - 1) +
                " " +
                y(e.l - 1, e.i) +
                " L " +
                x(e.l) +
                " " +
                y(e.l, e.j);
              return (
                <g
                  key={[e.l, e.i, e.j].join("-")}
                  className="edge"
                  onClick={() => choose({ layer: e.l, node: e.j, from: e.i })}
                >
                  <title>
                    {id(e.l - 1, e.i) +
                      " → " +
                      id(e.l, e.j) +
                      " · " +
                      mode +
                      " " +
                      fmt(e.v)}
                  </title>
                  <path
                    d={path}
                    stroke={muted ? "#a0a7aa" : col}
                    strokeDasharray={e.v < 0 ? "4 2" : undefined}
                    vectorEffect="non-scaling-stroke"
                    strokeWidth={strokeWidth}
                    opacity={opacity}
                  />
                  <path d={path} stroke="transparent" strokeWidth={8} />
                  {playing &&
                    !muted &&
                    Math.abs(e.v) > 1e-10 &&
                    e.l === (back ? step : step + 1) && (
                      <circle
                        key={step}
                        className="signal-pulse"
                        r={1 + 0.65 * strength}
                        opacity={0.66}
                        fill={col}
                        style={{
                          offsetPath: 'path("' + path + '")',
                          animationDirection: back ? "reverse" : "normal",
                        }}
                      />
                    )}
                  {e.focused && byLayer.get(e.l)?.from !== undefined && (
                    <text
                      x={(x(e.l) + x(e.l - 1)) / 2}
                      y={(y(e.l, e.j) + y(e.l - 1, e.i)) / 2 - 5}
                      fill={col}
                    >
                      {e.v < 0 ? "−" : "+"}
                    </text>
                  )}
                </g>
              );
            })}
            {positions.flatMap((list, l) =>
              list.map((i) => {
                const selected = byLayer.get(l)?.node === i,
                  col =
                    l === 0
                      ? "#85b5d8"
                      : l === sizes.length - 1
                        ? "#d3ed8e"
                        : l === 1
                          ? "#ad9cdd"
                          : "#97c8c5";
                return (
                  <g
                    key={l + ":" + i}
                    role="button"
                    tabIndex={0}
                    aria-label={"Select " + id(l, i)}
                    aria-pressed={selected}
                    onClick={() => choose({ layer: l, node: i })}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        choose({ layer: l, node: i });
                      }
                    }}
                    className="node"
                    opacity={active(l) ? 1 : 0.38}
                  >
                    <title>{id(l, i) + " activation " + fmt(t.a[l][i])}</title>
                    {selected && (
                      <circle
                        cx={x(l)}
                        cy={y(l, i)}
                        r={20}
                        fill="none"
                        stroke={col}
                        strokeDasharray="2 3"
                      />
                    )}
                    <circle
                      cx={x(l)}
                      cy={y(l, i)}
                      r={14.5}
                      fill="#21262c"
                      stroke={col}
                      strokeWidth={selected ? 2.6 : 1.4}
                    />
                    <circle
                      cx={x(l)}
                      cy={y(l, i)}
                      r={10.7}
                      fill={col}
                      opacity={0.09 + 0.25 * Math.min(1, Math.abs(t.a[l][i]))}
                    />
                    <text
                      x={x(l)}
                      y={y(l, i) + 3.6}
                      fill={col}
                      className="nodetext"
                    >
                      {l === 0 ? "x" : l === sizes.length - 1 ? "y" : "h"}
                      {i}
                    </text>
                  </g>
                );
              }),
            )}
          </svg>
        </div>
      )}
      {distributions.some(Boolean) && (
        <details className="distributions">
          <summary>Layer activation distributions</summary>
          {distributions.map(
            (d, l) =>
              d && (
                <div key={l}>
                  <span>
                    {layerName(l, r.layers.length)} · {sizes[l]} units
                  </span>
                  <div className="hist">
                    {d.bins.map((count, k) => (
                      <i
                        key={k}
                        title={count + " neurons"}
                        style={{
                          height: 2 + (18 * count) / Math.max(...d.bins) + "px",
                        }}
                      />
                    ))}
                  </div>
                  <code>
                    {fmt(d.lo)} … {fmt(d.hi)}
                  </code>
                </div>
              ),
          )}
        </details>
      )}
      {reverse && (
        <div className="trace-note">
          Sample gradient at epoch {f.epoch} · loss {fmt(reverse.loss)} ·
          tracing {layerName(step, r.layers.length)}
        </div>
      )}
      <div className="legend">
        <span>
          <i className="pos" /> + Positive
        </span>
        <span>
          <i className="neg" /> − Negative
        </span>
        <span>
          {reverse && mode === "Signal"
            ? "Backward · width = |weight × destination delta|"
            : "Width = " +
              (mode === "Signal" ? "contribution" : "weight") +
              " magnitude"}
        </span>
      </div>
      <div className="transport">
        <div className="inline">
          <button
            className="play"
            aria-label={playing ? "Pause signal" : "Play signal"}
            onClick={play}
          >
            {playing ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button
            aria-label="Previous layer"
            onClick={() => setStep(Math.max(0, step - 1))}
          >
            <ChevronLeft size={16} />
          </button>
          <button
            aria-label="Next layer"
            onClick={() => setStep(Math.min(sizes.length - 1, step + 1))}
          >
            <ChevronRight size={16} />
          </button>
          <span className="mono">
            {back ? "← " : "→ "}
            {layerName(step, r.layers.length)}
          </span>
        </div>
        <button disabled={!target} onClick={toggleBack}>
          <CornerDownRight size={14} />
          {back ? "Step forward" : "Step backward"}
        </button>
      </div>
    </section>
  );
}
