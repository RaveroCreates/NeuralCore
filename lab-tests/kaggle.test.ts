import test from "node:test";
import assert from "node:assert/strict";
import { chunkSize, operate } from "../server/kaggle.mjs";
const token = "local-test-credential";
const job = {
  owner: "example",
  slug: "neuralcore-acf41df7-4ccf-4103-9fb1-02b03af0b462",
};
const config = {
  source: "csv",
  csv: "x,label\n1,a\n2,b\n",
  name: "Test",
  hidden: [3],
  epochs: 2,
  batch: 1,
  rate: 0.03,
  target: "label",
};
test("submission builds a private offline notebook with no API token in its source", async () => {
  let pushed = false;
  const fetcher = async (url, init) => {
    const body = JSON.parse(init.body);
    assert.equal(init.headers.Authorization, "Bearer " + token);
    if (url.endsWith("IntrospectToken"))
      return Response.json({ active: true, username: "example" });
    assert.ok(url.endsWith("SaveKernel"));
    pushed = true;
    assert.equal(body.slug, job.owner + "/" + job.slug);
    assert.equal(body.isPrivate, true);
    assert.equal(body.enableGpu, false);
    assert.equal(body.enableInternet, false);
    assert.deepEqual(body.datasetDataSources, []);
    const source = JSON.parse(body.text).cells[0].source;
    assert.ok(source.includes("Save.KaggleTrain"));
    assert.ok(!source.includes(token));
    assert.deepEqual(
      JSON.parse(
        Buffer.from(
          source.match(/b64decode\('([^']+)'\)/)[1],
          "base64",
        ).toString(),
      ),
      config,
    );
    return Response.json({ ref: body.slug });
  };
  assert.deepEqual(
    await operate({ action: "start", ...job, config }, token, fetcher),
    { status: "queued" },
  );
  assert.ok(pushed);
});
test("Kaggle status and application-level auth errors propagate", async () => {
  const poll = (data) =>
    operate({ action: "status", ...job }, token, async () =>
      Response.json(data),
    );
  assert.equal((await poll({})).status, "queued");
  assert.equal((await poll({ status: "RUNNING" })).status, "running");
  assert.equal(
    (await poll({ status: 3, failureMessage: "CSV lacks a target" })).message,
    "CSV lacks a target",
  );
  await assert.rejects(poll({ code: 403, message: "denied" }), { status: 403 });
  await assert.rejects(
    operate({ action: "start", ...job, config }, token, async () =>
      Response.json({ active: true, username: "another-user" }),
    ),
    { status: 403 },
  );
});
test("download is bounded to Kaggle output and splits at the function payload limit", async () => {
  const contents = Buffer.alloc(chunkSize + 17, 66),
    url = "https://www.kaggleusercontent.com/kf/test/recording";
  const fetcher = async (where, init) => {
    if (typeof where === "string")
      return Response.json({ files: [{ fileName: "training.ncrun", url }] });
    assert.equal(where.toString(), url);
    assert.equal(init.headers.Authorization, undefined);
    const from = Number(init.headers.Range.match(/bytes=(\d+)/)[1]);
    const part = contents.subarray(from, from + chunkSize);
    return new Response(part, {
      status: 206,
      headers: {
        "Content-Range":
          "bytes " +
          from +
          "-" +
          (from + part.length - 1) +
          "/" +
          contents.length,
      },
    });
  };
  const download = (offset, f = fetcher) =>
    operate({ action: "result", ...job, offset }, token, f);
  const parts = await Promise.all([download(0), download(chunkSize)]);
  assert.deepEqual(Buffer.concat(parts.map((p) => p.bytes)), contents);
  await assert.rejects(download(3), { status: 400 });
  await assert.rejects(
    download(0, async () =>
      Response.json({
        files: [{ fileName: "training.ncrun", url: "http://localhost/test" }],
      }),
    ),
    { status: 502 },
  );
});
