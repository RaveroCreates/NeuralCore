import { operate, RequestError } from "../server/kaggle.mjs";

export default async function handler(req, res) {
  res.setHeader("Cache-Control", "private, no-store");
  res.setHeader("X-Content-Type-Options", "nosniff");
  function json(status, data) {
    res.statusCode = status;
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify(data));
  }
  try {
    if (req.method !== "POST") {
      res.setHeader("Allow", "POST");
      return json(405, { error: "Use POST." });
    }
    if (
      req.headers.origin &&
      new URL(req.headers.origin).host !== req.headers.host
    )
      return json(403, { error: "Cross-origin requests are disabled." });
    if (!req.headers["content-type"]?.startsWith("application/json"))
      return json(415, { error: "Send a JSON request." });
    const token = req.headers.authorization?.match(/^Bearer (.+)$/)?.[1];
    if (!token) return json(401, { error: "Connect a Kaggle API token." });
    let body = req.body;
    if (body === undefined) {
      const chunks = [];
      let size = 0;
      for await (const chunk of req) {
        size += chunk.length;
        if (size > 2 * 1024 * 1024)
          return json(413, {
            error: "Upload a smaller CSV or use a Kaggle dataset.",
          });
        chunks.push(chunk);
      }
      body = Buffer.concat(chunks).toString("utf8");
    }
    if (typeof body === "string") {
      try {
        body = JSON.parse(body);
      } catch {
        return json(400, { error: "Invalid JSON request." });
      }
    }
    const result = await operate(body, token);
    if (result.bytes) {
      res.setHeader("Content-Type", "application/octet-stream");
      res.setHeader("X-Recording-Size", String(result.total));
      res.end(result.bytes);
    } else json(200, result);
  } catch (e) {
    json(e instanceof RequestError ? e.status : 502, {
      error:
        e instanceof RequestError
          ? e.message
          : "Could not reach the Kaggle service. Check job status before submitting again.",
    });
  }
}
