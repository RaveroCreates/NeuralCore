import { useEffect, useState } from "react";
import { MousePointerClick, SlidersHorizontal, Crosshair, Sparkles, X, HelpCircle } from "lucide-react";

const KEY = "nc-coach-done";
const STEPS = [
  { icon: MousePointerClick, title: "1 · Pick a digit", body: "On the left, choose a handwritten digit sample. Each is an 8×8 image — 64 pixel values become the network's 64 inputs." },
  { icon: SlidersHorizontal, title: "2 · Replay training", body: "Drag the timeline at the bottom. Watch the prediction and connection strengths change as the model learns, epoch by epoch." },
  { icon: Crosshair, title: "3 · Inspect a neuron", body: "Click any neuron or connection in the graph. The Inspector on the right explains its weight, activation and contribution." },
  { icon: Sparkles, title: "You're ready", body: "Green links are positive weights, purple are negative, and thicker means stronger. Reopen this guide anytime from the help button." },
];

export function useCoach() {
  const [done, setDone] = useState(() => {
    try { return localStorage.getItem(KEY) === "1"; } catch { return false; }
  });
  const finish = () => {
    setDone(true);
    try { localStorage.setItem(KEY, "1"); } catch {}
  };
  return { done, finish, reopen: () => setDone(false) };
}

export default function Coach({ onClose }: { onClose: () => void }) {
  const [i, setI] = useState(0);
  const step = STEPS[i];
  const last = i === STEPS.length - 1;
  const Icon = step.icon;
  useEffect(() => {
    const h = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [onClose]);
  return (
    <div className="nc-coach" role="region" aria-label="Getting started guide">
      <div className="nc-coach-icon"><Icon size={20} /></div>
      <div className="nc-coach-body">
        <div className="nc-coach-head">
          <b>{step.title}</b>
          <button className="nc-coach-x" aria-label="Close guide" onClick={onClose}><X size={15} /></button>
        </div>
        <p>{step.body}</p>
      </div>
      <div className="nc-coach-foot">
        <span className="nc-coach-dots">
          {STEPS.map((_, n) => (
            <i key={n} className={n === i ? "on" : ""} onClick={() => setI(n)} />
          ))}
        </span>
        <div className="nc-coach-nav">
          {i > 0 && <button onClick={() => setI(i - 1)}>Back</button>}
          <button className="nc-coach-next" onClick={() => (last ? onClose() : setI(i + 1))}>
            {last ? "Start exploring" : "Next"}
          </button>
        </div>
      </div>
    </div>
  );
}

export function CoachButton({ onClick }: { onClick: () => void }) {
  return (
    <button className="nc-coach-reopen" onClick={onClick} aria-label="Open getting started guide">
      <HelpCircle size={15} /> New here?
    </button>
  );
}
