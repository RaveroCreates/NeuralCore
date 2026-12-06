// Run with Python and Java 17+ on PATH, or set PYTHON and NCRUN_JAVA.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  mkdtemp,
  mkdir,
  readFile,
  readdir,
  rm,
  writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { notebook } from "../server/kaggle.mjs";
import { validate } from "../lab/core.ts";
const dir = await mkdtemp(join(tmpdir(), "neuralcore-notebook-"));
const csv = "a,label,b\n0,left,1\n1,right,0\n0,left,0\n1,right,1\n";
try {
  const mounted = join(dir, "inputs", "datasets", "test", "demo");
  await mkdir(mounted, { recursive: true });
  await writeFile(join(mounted, "rows.csv"), csv);
  for (const source of ["csv", "dataset"]) {
    const work = join(dir, source);
    const config = {
      name: "Round trip",
      target: "label",
      hidden: [4],
      epochs: 3,
      batch: 2,
      rate: 0.03,
      studio: {layers:[{size:4,activation:"sigmoid",weight:"he_normal",bias:"small",biasValue:0.01}],output:{activation:"softmax",weight:"xavier_uniform",bias:"zero",biasValue:0},loss:"cross_entropy",schedule:"step",stepSize:2,factor:0.5,decay:0.01,power:2,workers:2,checkpoint:2,shuffle:true,dataSeed:42},
      source,
      ...(source === "csv" ? { csv } : { path: "rows.csv" }),
    };
    const sourceText = JSON.parse(await notebook(config)).cells[0].source;
    const script = join(dir, "train.py");
    await writeFile(script, sourceText);
    execFileSync(process.env.PYTHON || "python", [script], {
      env: {
        ...process.env,
        NCRUN_WORK: work,
        NCRUN_INPUT: join(dir, "inputs"),
      },
      stdio: "pipe",
    });
    assert.deepEqual(await readdir(work), ["training.ncrun"]);
    const run = validate(
      JSON.parse(await readFile(join(work, "training.ncrun"), "utf8")),
    );
    assert.deepEqual(
      run.frames.map((f) => f.epoch),
      [0, 2, 3],
    );
    assert.deepEqual(run.features, ["a", "b"]);
    assert.deepEqual(run.labels, ["left", "right"]);
    assert.equal(run.examples.length, 4);
    assert.equal(run.name, "Round trip");
    assert.equal(run.layers[0].activation, "sigmoid");
    assert.equal(run.execution.effectiveWorkers, 2);
    assert.match(run.execution.sourceSha256, /^[0-9a-f]{64}$/);
    console.log("Java recording verified for", source);
  }
} finally {
  await rm(dir, { recursive: true, force: true });
}
