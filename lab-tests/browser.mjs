import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";
import { initial } from "../lab/core.ts";
const base = process.argv[2] || "http://127.0.0.1:4783";
const executablePath = process.env.BROWSER_EXE || undefined;
const browser = await chromium.launch({ executablePath });
const page = await browser.newPage({
  viewport: { width: 1440, height: 1000 },
  reducedMotion: "reduce",
});
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const source = path.resolve(".lab-checks");
async function upload(file) {
  await page.getByRole("button", { name: "Open model", exact: true }).click();
  await page.locator('input[accept=".ncrun,.json"]').setInputFiles(file);
  await page.locator("dialog").waitFor({ state: "hidden" });
}
const waitText = (s) => page.getByText(s, { exact: true }).first().waitFor();
const btn = (name) => page.getByRole("button", { name, exact: true });
async function chart(n) {
  const range = page.getByRole("slider", { name: "Epoch timeline" });
  await range.focus();
  await range.press("Home");
  for (let i = 0; i < n; i++) await range.press("ArrowRight");
  console.log(
    "Scrubbed",
    n,
    "in",
    await page.locator(".modelname b").innerText(),
    await page.locator(".epochstats b").innerText(),
  );
  await page.waitForFunction(
    (n) =>
      document
        .querySelector(".epochstats b")
        ?.textContent.trim()
        .startsWith(n + " "),
    n,
  );
}
try {
  await page.goto(base);
  await waitText("Iris classifier");
  const firstHidden = btn("Select L1 · N4");
  const secondHidden = btn("Select L2 · N1");
  const selectedNodes = page.locator('.node[aria-pressed="true"]');
  await firstHidden.click();
  await secondHidden.click();
  assert.equal(await selectedNodes.count(), 2);
  await firstHidden.click();
  assert.equal(await selectedNodes.count(), 0);
  await secondHidden.click();
  await firstHidden.click();
  assert.equal(await selectedNodes.count(), 2);
  await page.locator(".plot").click({position: {x: 3, y: 3}});
  assert.equal(await selectedNodes.count(), 0);
  await btn("Play signal").click();
  await btn("Pause signal").waitFor();
  await btn("Pause signal").click();
  await upload(path.join(source, "converted.ncrun"));
  await page.getByLabel("Feature 0", { exact: true }).fill("2");
  await page.getByLabel("Feature 1", { exact: true }).fill("-1");
  await waitText("3.750");
  await upload(path.join(source, "torch.ncrun"));
  await chart(0);
  await btn("Toggle connection table").click();
  await page.locator("tbody tr").first().click();
  await btn(
    "Pin selection",
  ).click(); /* The selected edge stays pinned across epochs. */
  await btn("Compare epoch").click();
  await chart(1);
  await waitText("Recorded Δweight");
  await btn("Compare this input").click();
  await page.getByLabel("A", { exact: true }).fill("3");
  await waitText("Clear comparison");
  await btn("Step backward").click();
  await page.locator(".trace-note").waitFor();
  await upload(path.join(source, "notebook/training.ncrun"));
  await waitText("My Kaggle classifier");
  await chart(2);
  const file = {
    name: "vector.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("a,b,label\n1,-2,A\n"),
  };
  await page.locator('.inputcard input[accept=".csv"]').setInputFiles(file);
  await page.waitForFunction(
    () =>
      document.querySelector(".inputcard select").selectedOptions[0]
        .textContent === "Row 1",
  );
  await btn("Train a network").click();
  await page
    .getByLabel("Run name", { exact: true })
    .fill("Browser verification");
  const trainCsv =
    "a,b,label\n" +
    Array.from({ length: 400 }, (_, i) =>
      [i % 2, (i >> 1) % 2, i % 2 ? "A" : "B"].join(","),
    ).join("\n");
  await page.locator('dialog input[accept=".csv"]').setInputFiles({
    name: "train.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(trainCsv),
  });
  await page.getByText("400 examples", { exact: false }).first().waitFor();
  await page.getByLabel("Epochs", { exact: true }).fill("4");
  await page.getByLabel("Batch size", { exact: true }).fill("4");
  await btn("Start training").click();
  await btn("Pause").click();
  await btn("Resume").waitFor();
  await btn("Resume").click();
  await page
    .locator(".trainingstatus")
    .waitFor({ state: "hidden", timeout: 60000 });
  await waitText("Browser verification");
  await chart(1);
  await waitText("Saved on this device");
  await page.reload();
  await waitText("Browser verification");
  await chart(2);
  const [dl] = await Promise.all([
    page.waitForEvent("download"),
    btn("Export run").click(),
  ]);
  const saved = JSON.parse(fs.readFileSync(await dl.path(), "utf8"));
  assert.equal(saved.frames.length, 5);
  const m = {
    version: 1,
    name: "Wide image model",
    inputSize: 16,
    features: [],
    labels: ["A", "B"],
    examples: [{ name: "Pixel input", x: Array(16).fill(0.1), y: [1, 0] }],
    loss: "cross_entropy",
    layers: [
      { size: 12, activation: "relu" },
      { size: 2, activation: "softmax" },
    ],
  };
  m.frames = [{ epoch: 0, params: initial(m.inputSize, m.layers) }];
  await upload({
    name: "image.ncrun",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(m)),
  });
  await btn("Image").click();
  await btn("Apply preprocessing").click();
  await page.getByLabel("Model input pixels").waitFor();
  await btn("Draw input").click();
  const c = page.getByLabel("Drawing pad");
  const box = await c.boundingBox();
  await page.mouse.move(box.x + 20, box.y + 20);
  await page.mouse.down();
  await page.mouse.move(box.x + 90, box.y + 90, { steps: 12 });
  await page.mouse.up();
  await page.locator('.inputcard input[accept="image/*"]').setInputFiles({
    name: "pixel.png",
    mimeType: "image/png",
    buffer: await c.screenshot(),
  });
  await btn("Find neuron").click();
  await page.getByLabel("Layer and neuron").fill("1:11");
  await btn("Find").click();
  await waitText("Neuron 11");
  await page.getByText("Layer activation distributions", { exact: true }).click();
  await page.getByText("Pixel sensitivity", { exact: true }).click();
  await page.locator('canvas[aria-label="Pixel sensitivity"]').waitFor();
  const imageDir = path.join(source, "training-images");
  const png = await c.screenshot();
  for (const label of ["light", "dark"]) {
    fs.mkdirSync(path.join(imageDir, label), { recursive: true });
    fs.writeFileSync(path.join(imageDir, label, "example.png"), png);
  }
  await btn("Train a network").click();
  await page.getByLabel("Run name", { exact: true }).fill("Image training");
  await btn("Image folders").click();
  await page.getByLabel("Width", { exact: true }).fill("4");
  await page.getByLabel("Height", { exact: true }).fill("4");
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    btn("Apply preprocessing").click(),
  ]);
  await chooser.setFiles(imageDir);
  await page.getByText("2 examples · 16 inputs · 2 outputs").waitFor();
  await page.getByLabel("Epochs", { exact: true }).fill("2");
  await btn("Start training").click();
  await waitText("Image training");
  await page.locator(".trainingstatus").waitFor({ state: "hidden" });
  await chart(1);
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  );
  await btn("Field guide").click();
  assert.equal(
    (await page.request.get(base + "/downloads/neuralcore-kit.zip")).status(),
    200,
  );
  assert.equal(
    (await page.request.get(base + "/downloads/NeuralCore.ipynb")).status(),
    200,
  );
  assert.deepEqual(errors, []);
  console.log(
    "PASS " +
      base +
      " | model import, numeric edits, prediction, edge pin, comparisons, gradients, Kaggle replay, CSV training, pause/resume, persistence, export, image drawing/upload, wide layers, mobile and downloads.",
  );
} finally {
  await browser.close();
}
