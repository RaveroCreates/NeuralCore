# NeuralCore work checkpoint

Latest commit: 80a7e67ed50b0bff0fdb4e387c08d53a8c07effe

## In-site Kaggle training

The training dialog accepts the Iris example, a local labeled CSV, or a mounted Kaggle dataset. It uses a tab-scoped Kaggle token to launch a private CPU notebook running NeuralCore’s Java engine. Users can check the job, reconnect after refresh, import the recording in chunks, and replay epochs in the lab.

Production deployment dpl_CyjTXfKYAj7KwekDpEJhDNmouVfJ is READY at https://neuralcore-jet.vercel.app. The local preview is available at http://127.0.0.1:4783.

The production build and five unit tests passed. Both generated notebook input modes ran locally with the shipped Java engine and produced validated epoch recordings. Local and production Chromium checks covered all three data sources, reconnect, job selection, import, and epoch replay with simulated Kaggle jobs. The full existing browser suite passed locally and in production. The deployed API rejected missing and invalid tokens. A live Kaggle public notebook output confirmed the signed download host and byte ranges.

Account-backed verification passed on December 5, 2026. The connected local lab submitted private Kaggle notebook neuralcore-49f40d69-038f-40ac-854f-cbe0eff46668, waited for completion, then opened and exported the result. The Java network had widths 4 → 8 → 4 → 3 and trained on 150 Iris examples. Its three recorded checkpoints were replayed on the freshly published Vercel site. The production timeline displayed the initial parameters at epoch 0, loss 0.9881 at epoch 1, and loss 0.8315 at epoch 2. The exported file is NeuralCore Iris smoke test.ncrun in Downloads. No further steps remain for this test.

## Initial browser lab

Previous commit: 642635870f63d61868a75b7167be6c68fadf6876

Implemented the React network lab, browser worker training, epoch replay, input and gradient inspection, portable run format, Java recorder/converter, framework exporters, and Kaggle notebook with downloadable training toolkit.

Verification: TypeScript/Vite production build, hand-calculated gradients and SGD changes, five Java regression suites, Java/PyTorch/Keras numerical parity, notebook execution with the shipped JAR, and local Chromium end-to-end tests passed. Browser checks cover CSV and image-folder training, pause/resume, persistence, imports, replay, and wide image models.

Deployment: READY on the existing neuralcore Vercel project. Public URL https://neuralcore-jet.vercel.app returned HTTP 200 with the new bundle. Chromium completed the full workflow against production, including training on CSV and image folders, reopening a recording from the notebook, comparing gradients and epochs, and replay after refresh.

Remaining work: none for the deployed browser lab. The notebook was exercised with local Java and Python; a run on Kaggle infrastructure would require a signed-in Kaggle session. The source commit is local on master. For further verification, generate parity fixtures with lab-tests/Parity.java and lab-tests/parity.py, then run node lab-tests/browser.mjs https://neuralcore-jet.vercel.app with Playwright Chromium installed.

## Neuron selection contrast

Completed with the user's usage override for this fix. Selecting a neuron focuses its incoming and outgoing connections. Background edges become faint neutral lines and their playback pulses are suppressed. Selecting an edge focuses that edge; Show all links restores the overview.

Verification: production build passed. Chromium checked input, both hidden layers, output, Signal and Weights, individual edge selection, clearing focus and playback locally and on https://neuralcore-jet.vercel.app. Deployment dpl_GzUGvT4AXVwddLSLzwoz4aYiKmpD is READY. No remaining steps for this change.

## Lighter connection styling

Softened overview and focused strokes, kept unrelated edges visible at 7% opacity and reduced playback marker size. TypeScript and Vite passed. Chromium verified both graph modes locally and on the production alias, including the eight focused links and 52 background links for the selected Iris neuron. Deployment dpl_5Ma3rs82ppPWSQ5BwRN5SB4yUcps is READY at https://neuralcore-jet.vercel.app. No remaining steps for this refinement.
## Focus within the selected incoming layer

Selecting a neuron highlights its incoming edges and fades only the other edges between those two layers. All other gaps keep their overview styling and playback. Selecting an edge focuses that edge within its own gap. Networks up to 4,000 links and 80 neurons per layer show all nodes and links. Larger networks retain the compact overview and full connection table.

Production build passed. Local and production Chromium verified input, hidden and output selection, exact edge selection, clearing focus, and all 216 connections of a 16–12–2 network. The tests compared paths and styles outside the selected gap against the overview. Deployment dpl_CsUZ2yL6JrLKv1514745zhLUCt2x is READY at https://neuralcore-jet.vercel.app. No remaining steps for this change.
## Multi-layer neuron selection

Completed the trace interaction refinement. One selected neuron per layer is retained in either traversal direction. Between two selected neighbors the connecting edge is highlighted. Repeat a selected neuron, click empty plot space, use Escape on a focused graph node, or choose Show all links to clear the trace and inspector.

Verification: TypeScript and Vite passed; full local Chromium flow passed. Focused Chromium checks passed on localhost and https://neuralcore-jet.vercel.app for forward and reverse traversal, same-layer replacement, clearing, pin reset, Signal and Weights. Production deployment dpl_4NP3R5gwWwJaGgQBU8MEunyq3RTh is READY. No remaining steps for this change.

## Trace both sides of a selected neuron

Commit 3e039dbfac08add4478411095bcf47c5e65eb738. Selecting a neuron highlights every incident edge to an unselected neighboring layer. Selecting a neighboring neuron narrows their shared gap to the connecting edge. Verified the Iris neuron’s four inbound and four outbound connections on production, plus the complete local browser regression suite. Live at https://neuralcore-jet.vercel.app (deployment dpl_5XN9xw6H7QLGmAtjuwPa66HZ8ZoX, READY). No remaining steps for the graph change.
