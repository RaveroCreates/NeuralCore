import { chromium } from "playwright";
import { mkdir, readFile, writeFile } from "node:fs/promises";

await mkdir("docs/images", { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 1200 }, deviceScaleFactor: 1, reducedMotion: "reduce" });
try {
  const base = "http://127.0.0.1:4783";
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/api/kaggle", route => {
    const body = route.request().postDataJSON();
    if (body.action === "connect") return route.fulfill({ json: { username: "demo-account" } });
    return route.abort();
  });
  await page.goto(base);
  await page.getByText("Iris classifier", { exact: true }).first().waitFor();
  await page.evaluate(() => document.fonts.ready);
  await page.getByRole("button", { name: "Select L1 · N4", exact: true }).click();
  await page.screenshot({path: "docs/images/network-lab.png", animations: "disabled"});
  await page.getByRole("button", {name:"Train a network",exact:true}).click();
  await page.getByRole("button", {name:"Kaggle",exact:true}).click();
  await page.getByLabel("Kaggle API token").fill("documentation-placeholder");
  await page.getByRole("button", {name:"Connect Kaggle",exact:true}).click();
  await page.getByRole("heading", {name:"Training Studio",exact:true}).waitFor();
  // Only the connection response is mocked. The screenshot is of the real compiled UI.
  const dialog = page.locator("dialog");
  await dialog.evaluate(el => {el.style.maxHeight = "none"; el.style.height = "auto"; el.style.position = "absolute"; el.style.top = "0"; el.style.margin = "0 auto";});
  const bounds = await dialog.boundingBox();
  await page.setViewportSize({ width: 1440, height: Math.min(3000, Math.max(1080, Math.ceil(bounds.height) + 40)) });
  await dialog.screenshot({path: "docs/images/training-studio.png", animations:"disabled"});
  await page.getByRole("button", {name:"Start on Kaggle",exact:true}).scrollIntoViewIfNeeded();
  await dialog.screenshot({path: "docs/images/training-controls.png", animations:"disabled"});
  if (errors.length) throw new Error(errors.join("\n"));
  const readme = await readFile("README.md", "utf8");
  if (!readme.includes("docs/images/network-lab.png")) {
    await writeFile("README.md", readme.replace("## Explore the Network Lab\n", "## Explore the Network Lab\n\n![Actual NeuralCore Network Lab showing the bundled Iris model](docs/images/network-lab.png)\n\n*Captured from the built website using its bundled Iris example.*\n").replace("## Kaggle Training Studio\n", "## Kaggle Training Studio\n\n![Actual configurable Kaggle Training Studio form](docs/images/training-studio.png)\n\n*Captured from the actual built interface using a simulated account connection; no credentials or live training are included.*\n"));
  }
  const current = await readFile("README.md", "utf8");
  if (!current.includes("docs/images/training-controls.png")) await writeFile("README.md", current.replace("![Kaggle notebook execution architecture]", "![Training mathematics, learning-rate schedules, execution and recording controls](docs/images/training-controls.png)\n\n![Kaggle notebook execution architecture]"));
} finally {
  await browser.close();
}
