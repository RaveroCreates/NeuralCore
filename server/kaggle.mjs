import { readFile } from "node:fs/promises";

export const chunkSize = 1024 * 1024;
export const maxResult = 64 * chunkSize;
const account = /^[a-zA-Z0-9_-]{1,64}$/;
const datasetRef = /^[a-zA-Z0-9_-]{1,64}\/[a-zA-Z0-9_-]{1,128}$/;
const jobSlug =
  /^neuralcore-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const statuses = [
  "queued",
  "running",
  "complete",
  "error",
  "cancel_requested",
  "cancel_acknowledged",
  "new_script",
];
export class RequestError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}
function check(ok, message, status = 400) {
  if (!ok) throw new RequestError(status, message);
}
function configOf(c) {
  check(
    c && typeof c.name === "string" && c.name.trim() && c.name.length <= 100,
    "Enter a run name of up to 100 characters.",
  );
  check(
    Array.isArray(c.hidden) &&
      c.hidden.length <= 6 &&
      c.hidden.every((n) => Number.isInteger(n) && n > 0 && n <= 2048),
    "Use up to six layer widths between 1 and 2048.",
  );
  check(
    Number.isInteger(c.epochs) &&
      c.epochs >= 1 &&
      c.epochs <= 1000 &&
      Number.isInteger(c.batch) &&
      c.batch >= 1 &&
      c.batch <= 4096 &&
      Number.isFinite(c.rate) &&
      c.rate > 0 &&
      c.rate <= 1,
    "Check the epochs, batch size, and learning rate.",
  );
  check(
    typeof c.target === "string" && c.target.length <= 256,
    "Invalid target column.",
  );
  const { name, hidden, epochs, batch, rate, target, source } = c;
  const config = { name, hidden, epochs, batch, rate, target, source };
  if (source === "dataset") {
    check(
      typeof c.dataset === "string" && datasetRef.test(c.dataset),
      "Use a Kaggle dataset reference such as owner/dataset.",
    );
    check(
      typeof c.path === "string" &&
        c.path.length <= 512 &&
        (!c.path ||
          (c.path.endsWith(".csv") &&
            !c.path.startsWith("/") &&
            !c.path.split("/").includes("..") &&
            !c.path.includes("\\"))),
      "Enter a relative CSV path.",
    );
    config.path = c.path;
  } else {
    check(
      source === "csv" &&
        typeof c.csv === "string" &&
        c.csv.trim() &&
        Buffer.byteLength(c.csv) <= 512 * 1024,
      "Upload a labeled CSV up to 512 KiB or attach a Kaggle dataset.",
    );
    config.csv = c.csv;
  }
  return config;
}
export async function notebook(c) {
  const [kit, program] = await Promise.all([
    readFile("public/downloads/neuralcore-kit.zip"),
    readFile("server/train.py", "utf8"),
  ]);
  const encoded = Buffer.from(JSON.stringify(c)).toString("base64");
  const source =
    "import base64, json\nCONFIG = json.loads(base64.b64decode('" +
    encoded +
    "'))\nKIT = '" +
    kit.toString("base64") +
    "'\n" +
    program;
  return JSON.stringify({
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: {
        display_name: "Python 3",
        language: "python",
        name: "python3",
      },
    },
    cells: [
      {
        id: "train",
        cell_type: "code",
        metadata: {},
        outputs: [],
        execution_count: null,
        source,
      },
    ],
  });
}
export async function operate(body, token, fetcher = fetch) {
  check(body && typeof body === "object", "Expected a JSON request.");
  check(
    typeof token === "string" && /^[A-Za-z0-9._~+/=-]{8,4096}$/.test(token),
    "Connect a Kaggle API token.",
    401,
  );
  async function rpc(method, data) {
    const service =
      method === "IntrospectToken"
        ? "security.OAuthService"
        : "kernels.KernelsApiService";
    const response = await fetcher(
      "https://api.kaggle.com/v1/" + service + "/" + method,
      {
        method: "POST",
        headers: {
          Authorization: "Bearer " + token,
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(data),
        signal: AbortSignal.timeout(25000),
        redirect: "error",
      },
    );
    const result = await response.json().catch(() => null);
    const status = response.ok ? Number(result?.code) : response.status;
    if (!response.ok || status >= 400) {
      const messages = {
        400: "Kaggle rejected this request. Check the dataset and training settings.",
        401: "Kaggle rejected the token. Reconnect with an active API token.",
        403: "Kaggle denied access. Check account verification and dataset permissions.",
        404: "Kaggle could not find this notebook or dataset.",
        429: "Kaggle’s rate or compute limit was reached. Try again later.",
      };
      if (method === "IntrospectToken" && [400, 401, 403, 404].includes(status))
        throw new RequestError(401, messages[401]);
      throw new RequestError(
        messages[status] ? status : 502,
        messages[status] || "Kaggle is temporarily unavailable.",
      );
    }
    check(
      result && typeof result === "object",
      "Kaggle returned an unreadable response.",
      502,
    );
    return result;
  }
  if (body.action === "connect" || body.action === "start") {
    const auth = await rpc("IntrospectToken", { token });
    check(
      auth.active &&
        typeof auth.username === "string" &&
        account.test(auth.username),
      "Kaggle rejected the token. Create or renew an API token in Kaggle settings.",
      401,
    );
    if (body.action === "connect") return { username: auth.username };
    check(
      body.owner === auth.username,
      "Reconnect to the account that owns this job.",
      403,
    );
  }
  check(
    typeof body.owner === "string" &&
      account.test(body.owner) &&
      typeof body.slug === "string" &&
      jobSlug.test(body.slug),
    "Invalid NeuralCore job reference.",
  );
  const ref = { userName: body.owner, kernelSlug: body.slug };
  if (body.action === "start") {
    const c = configOf(body.config);
    const result = await rpc("SaveKernel", {
      slug: body.owner + "/" + body.slug,
      newTitle: body.slug,
      text: await notebook(c),
      language: "python",
      kernelType: "notebook",
      isPrivate: true,
      enableGpu: false,
      enableInternet: false,
      datasetDataSources: c.source === "dataset" ? [body.config.dataset] : [],
    });
    check(
      !result.invalidDatasetSources?.length,
      "Kaggle could not attach this dataset. Check the reference and its access settings.",
      422,
    );
    check(
      !result.error && (result.ref || result.url || result.kernelId),
      "Kaggle did not accept the notebook. Check your notebook quota and account verification.",
      422,
    );
    return { status: "queued" };
  }
  if (body.action === "status") {
    const data = await rpc("GetKernelSessionStatus", ref);
    const raw = data.status ?? 0;
    const status =
      typeof raw === "number" ? statuses[raw] : String(raw).toLowerCase();
    check(
      statuses.includes(status),
      "Kaggle returned an unrecognized job state.",
      502,
    );
    return {
      status,
      message:
        typeof data.failureMessage === "string"
          ? data.failureMessage.slice(0, 600)
          : "",
    };
  }
  check(body.action === "result", "Unknown Kaggle action.");
  const offset = body.offset;
  check(
    Number.isSafeInteger(offset) &&
      offset >= 0 &&
      offset < maxResult &&
      offset % chunkSize === 0,
    "Invalid recording offset.",
  );
  const list = await rpc("ListKernelSessionOutput", { ...ref, pageSize: 100 });
  const file = list.files?.find((f) => f.fileName === "training.ncrun");
  check(
    file?.url,
    "The recording is not available yet. Check the job status and retry.",
    409,
  );
  const url = new URL(file.url);
  check(
    url.protocol === "https:" &&
      !url.username &&
      !url.password &&
      !url.port &&
      (url.hostname === "www.kaggleusercontent.com" ||
        url.hostname === "storage.googleapis.com" ||
        url.hostname.endsWith(".storage.googleapis.com") ||
        url.hostname === "storage.cloud.google.com"),
    "Unexpected Kaggle output location.",
    502,
  );
  const part = await fetcher(url, {
    headers: { Range: "bytes=" + offset + "-" + (offset + chunkSize - 1), "Accept-Encoding": "identity" },
    redirect: "error",
    signal: AbortSignal.timeout(25000),
  });
  const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(
    part.headers.get("content-range") ?? "",
  );
  const length = Number(part.headers.get("content-length") ?? NaN);
  const total = range ? Number(range[3]) : length;
  check(
    Number.isSafeInteger(total) && total > 0 && total <= maxResult,
    "This recording exceeds the 64 MiB import limit or has no reported size.",
    413,
  );
  const expected = Math.min(chunkSize, total - offset);
  check(
    expected > 0 &&
      ((part.status === 206 &&
        range &&
        Number(range[1]) === offset &&
        Number(range[2]) === offset + expected - 1) ||
        (part.status === 200 && !offset && total <= chunkSize)),
    "Kaggle could not return this part of the recording.",
    502,
  );
  const bytes = Buffer.from(await part.arrayBuffer());
  check(
    bytes.length === expected,
    "The transfer was interrupted. Retry the import.",
    502,
  );
  return { bytes, total };
}
