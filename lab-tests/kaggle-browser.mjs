import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { chromium } from "playwright";
const base = process.argv[2] || "http://127.0.0.1:4783";
const browser = await chromium.launch({
  executablePath: process.env.BROWSER_EXE,
});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const example = JSON.parse(await readFile("public/iris.ncrun", "utf8"));
  example.name = "Kaggle browser test";
  const bytes = Buffer.from(JSON.stringify(example));
  let started,
    status = "running";
  await page.route("**/api/kaggle", async (route) => {
    const req = route.request(),
      b = req.postDataJSON();
    assert.equal(req.headers().authorization, "Bearer test-credential");
    if (b.action === "connect")
      return route.fulfill({ json: { username: "testuser" } });
    if (b.action === "start") {
      started = b;
      return route.fulfill({ json: { status: "queued" } });
    }
    assert.equal(b.slug, started.slug);
    if (b.action === "status") return route.fulfill({ json: { status } });
    assert.equal(b.action, "result");
    return route.fulfill({
      body: bytes,
      headers: {
        "content-type": "application/octet-stream",
        "x-recording-size": String(bytes.length),
      },
    });
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  async function enter() {
    await button("Train a network").click();
    await button("Kaggle").click();
    await page.getByLabel("Kaggle API token").fill("test-credential");
    await button("Connect Kaggle").click();
  }
  await page.goto(base);
  await enter();
  await page.getByLabel("Training data").selectOption("dataset");
  await page.getByRole("textbox", {name:"Kaggle dataset", exact:true}).fill("user/iris");
  await page.getByLabel("CSV path inside dataset").fill("flowers.csv");
  await button("Start on Kaggle").click();
  await page.getByText("Training on Kaggle", { exact: true }).waitFor();
  assert.equal(started.config.dataset, "user/iris");
  assert.equal(started.config.path, "flowers.csv");
  await page.reload();
  await enter();
  await page.getByText("Training on Kaggle", { exact: true }).waitFor();
  assert.ok(
    !(await page.evaluate(() => JSON.stringify(localStorage))).includes(
      "test-credential",
    ),
  );
  status = "complete";
  await button("Check status").click();
  await button("Open recorded run").click();
  await page
    .locator(".modelname b")
    .filter({ hasText: "Kaggle browser test" })
    .waitFor();
  const slider = page.getByRole("slider", { name: "Epoch timeline" });
  await slider.focus();
  await slider.press("Home");
  assert.equal(await slider.inputValue(), "0");
  await button("Train a network").click();
  await button("New job").click();
  await button("Start on Kaggle").click();
  await button("Open recorded run").waitFor();
  assert.equal(started.config.target, "species");
  assert.equal(started.config.csv.trim().split("\n").length, 151);
  await button("New job").click();
  await page.getByLabel("Training data").selectOption("csv");
  await page.locator('dialog input[type=file]').setInputFiles({
    name:"training.csv", mimeType:"text/csv",
    buffer:Buffer.from("a,label,b\n1,A,2\n3,B,4\n"),
  });
  await page.getByLabel("Target column").selectOption("label");
  await button("Start on Kaggle").click();
  await button("Open recorded run").waitFor();
  assert.equal(started.config.target,"label");
  assert.equal(started.config.csv,"a,label,b\n1,A,2\n3,B,4\n");
  assert.deepEqual(errors, []);
  console.log("Kaggle browser workflow passed (simulated remote job).");
} finally {
  await browser.close();
}
