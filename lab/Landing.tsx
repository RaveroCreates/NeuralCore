import React, { useEffect, useRef } from "react";
import {
  Waypoints,
  Github,
  FlaskConical,
  FolderOpen,
  ArrowRight,
  Cpu,
  Eye,
  SlidersHorizontal,
} from "lucide-react";

const DISMISSED_KEY = "nc-landing-dismissed";

export function useLanding() {
  const [show, setShow] = React.useState(false);
  useEffect(() => {
    if (!localStorage.getItem(DISMISSED_KEY)) setShow(true);
  }, []);
  function open() { setShow(true); }
  function dismiss() {
    localStorage.setItem(DISMISSED_KEY, "1");
    setShow(false);
  }
  return { show, open, dismiss };
}

interface LandingProps {
  onEnterLab: () => void;
  onOpenModel: () => void;
  onTrain: () => void;
  onDismiss: () => void;
}

export default function Landing({
  onEnterLab,
  onOpenModel,
  onTrain,
  onDismiss,
}: LandingProps) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.opacity = "0";
    el.style.transform = "translateY(12px)";
    requestAnimationFrame(() => {
      el.style.transition = "opacity 0.4s ease, transform 0.4s ease";
      el.style.opacity = "1";
      el.style.transform = "translateY(0)";
    });
  }, []);

  function enter() { onDismiss(); onEnterLab(); }
  function openModel() { onDismiss(); onOpenModel(); }
  function train() { onDismiss(); onTrain(); }

  return (
    <div className="nc-landing" ref={ref} role="main" aria-label="NeuralCore welcome">
      <div className="nc-landing-inner">

        {/* ── Header bar ── */}
        <div className="nc-landing-topbar">
          <div className="nc-landing-brand">
            <img src="/mark.svg" alt="NeuralCore" width={28} height={28} />
            <span className="nc-landing-brand-name">NeuralCore</span>
            <span className="nc-landing-badge">BETA</span>
          </div>
          <a
            href="https://github.com/RaveroCreates/NeuralCore"
            target="_blank"
            rel="noreferrer"
            className="nc-landing-gh-link"
          >
            <Github size={15} />
            GitHub
          </a>
        </div>

        {/* ── Hero ── */}
        <section className="nc-hero">
          <div className="nc-hero-eyebrow">Free · No signup for demo</div>
          <h1 className="nc-hero-h1">
            Watch a neural network<br />
            <span className="nc-accent">learn, epoch by epoch.</span>
          </h1>
          <p className="nc-hero-sub">
            NeuralCore is a free, visual Network Lab for ML beginners and
            developers. Write or load a network, replay every training
            checkpoint, and inspect topology, weights and loss curves —
            all in the browser.
          </p>

          {/* CTAs */}
          <div className="nc-ctas">
            <button className="nc-cta-primary" onClick={enter}>
              <Waypoints size={17} />
              Open Network Lab
              <ArrowRight size={15} />
            </button>
            <button className="nc-cta-secondary" onClick={openModel}>
              <FolderOpen size={15} />
              Open a model
            </button>
            <button className="nc-cta-secondary" onClick={train}>
              <FlaskConical size={15} />
              Train with Kaggle
            </button>
          </div>

          {/* Proof strip */}
          <div className="nc-proof-strip">
            <div className="nc-proof-item">
              <span className="nc-proof-num">120</span>
              <span className="nc-proof-label">epoch checkpoints<br/>in the demo run</span>
            </div>
            <div className="nc-proof-sep" />
            <div className="nc-proof-item">
              <span className="nc-proof-num">97%</span>
              <span className="nc-proof-label">validation accuracy<br/>on digits demo</span>
            </div>
            <div className="nc-proof-sep" />
            <div className="nc-proof-item">
              <span className="nc-proof-num">64</span>
              <span className="nc-proof-label">pixel inputs<br/>from an 8×8 digit image</span>
            </div>
            <div className="nc-proof-sep" />
            <div className="nc-proof-item">
              <span className="nc-proof-num">0</span>
              <span className="nc-proof-label">frameworks used —<br/>from-scratch Java engine</span>
            </div>
          </div>
        </section>

        {/* ── How it works ── */}
        <section className="nc-how">
          <div className="nc-how-eyebrow">Start here</div>
          <h2 className="nc-how-h2">Three steps to understand a neural network</h2>
          <div className="nc-steps">
            <div className="nc-step">
              <div className="nc-step-icon"><Eye size={20} /></div>
              <div className="nc-step-num">01</div>
              <h3 className="nc-step-title">Pick a handwritten digit</h3>
              <p className="nc-step-body">
                The demo loads 1,797 real handwritten digit images (8×8 pixels).
                Each image becomes 64 pixel inputs. Pick any sample to see the
                network's guess for that digit.
              </p>
            </div>
            <div className="nc-step">
              <div className="nc-step-icon"><SlidersHorizontal size={20} /></div>
              <div className="nc-step-num">02</div>
              <h3 className="nc-step-title">Drag the epoch timeline</h3>
              <p className="nc-step-body">
                Scrub through 120 training checkpoints. Watch training loss fall,
                validation accuracy climb, and connection weights shift as the
                network learns the data.
              </p>
            </div>
            <div className="nc-step">
              <div className="nc-step-icon"><Cpu size={20} /></div>
              <div className="nc-step-num">03</div>
              <h3 className="nc-step-title">Select a neuron or connection</h3>
              <p className="nc-step-body">
                Click any node or edge in the topology graph to inspect its
                weight, activation, gradient and epoch-by-epoch change in the
                Inspector panel.
              </p>
            </div>
          </div>
        </section>

        {/* ── Feature strip ── */}
        <section className="nc-features">
          <div className="nc-feature">
            <div className="nc-feature-label">Network topology</div>
            <div className="nc-feature-desc">
              Positive and negative weights shown as colour-coded links.
              Thickness scales with contribution strength.
            </div>
          </div>
          <div className="nc-feature">
            <div className="nc-feature-label">Loss curves</div>
            <div className="nc-feature-desc">
              Training loss and validation loss plotted across all checkpoints.
              Jump to any epoch instantly.
            </div>
          </div>
          <div className="nc-feature">
            <div className="nc-feature-label">Kaggle training</div>
            <div className="nc-feature-desc">
              Connect your Kaggle account to submit a full training job on your
              own CSV dataset and open the results here.
            </div>
          </div>
          <div className="nc-feature">
            <div className="nc-feature-label">From-scratch Java engine</div>
            <div className="nc-feature-desc">
              No TensorFlow. No PyTorch. The core is a hand-written dense
              neural-network engine — fully inspectable on GitHub.
            </div>
          </div>
        </section>

        {/* ── Bottom CTA ── */}
        <div className="nc-bottom-cta">
          <button className="nc-cta-primary" onClick={enter}>
            <Waypoints size={17} />
            Open the Network Lab
            <ArrowRight size={15} />
          </button>
          <div className="nc-bottom-links">
            <a
              href="https://github.com/RaveroCreates/NeuralCore"
              target="_blank"
              rel="noreferrer"
            >
              View source on GitHub
            </a>
            <span className="nc-dot">·</span>
            <a href="https://neuralcore.ravero.in" target="_self">
              neuralcore.ravero.in
            </a>
          </div>
          <div className="nc-footnote">
            Demo dataset: scikit-learn load_digits (8×8 handwritten digits, 10 classes, 1,797 samples). Iris remains selectable as a second demo.
            Free to use. No signup required for the demo.
          </div>
        </div>

      </div>
    </div>
  );
}
