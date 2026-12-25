// node --test tests/demo_worker.test.mjs
import { test } from "node:test";
import assert from "node:assert";
import { readFileSync } from "node:fs";
import worker, { MAX_Q, RATE_LIMIT, allowed } from "../demo-worker/index.js";

const CHUNKS = JSON.parse(readFileSync(new URL("../demo-worker/chunks.json", import.meta.url)));
function setup(reply = "Gross profit was 87.1 [1].") {
  const seen = [];
  return { seen, env: { AI: { run: async (_m, input) => { seen.push(input); if (reply instanceof Error) throw reply; return { response: reply }; } } } };
}
const ask = (question, env, ip = String(Math.random())) =>
  worker.fetch(new Request("https://demo.test/ask", { method: "POST", headers: { "cf-connecting-ip": ip }, body: JSON.stringify({ question }) }), env);

test("the page opens", async () => {
  const r = await worker.fetch(new Request("https://demo.test/"), {});
  assert.equal(r.status, 200);
  assert.match(await r.text(), /Ask the documents/);
});
test("a finance question finds the table and shows its sources", async () => {
  const { env, seen } = setup();
  const body = await (await ask("What was gross profit in FY2025?", env)).json();
  assert.match(body.sources[0].text, /Gross profit \| 72\.0 \| 79\.2 \| 87\.1/);
  assert.match(seen[0].messages[1].content, /87\.1/);
});
test("a job question finds the right advert", async () => {
  const body = await (await ask("Which job is at Heathrow Airport?", setup().env)).json();
  assert.match(body.sources[0].text, /Heathrow/);
});
test("a question the files do not cover never reaches the model", async () => {
  const { env, seen } = setup();
  const body = await (await ask("Who won the 1998 football championship trophy?", env)).json();
  assert.match(body.answer, /I don't know/);
  assert.equal(seen.length, 0);
});
test("empty, long and broken questions are refused", async () => {
  const { env, seen } = setup();
  assert.equal((await ask("  ", env)).status, 400);
  assert.equal((await ask("a".repeat(MAX_Q + 1), env)).status, 400);
  assert.equal((await worker.fetch(new Request("https://demo.test/ask", { method: "POST", body: "x" }), env)).status, 400);
  assert.equal(seen.length, 0);
});
test("the limit counts each visitor alone", () => {
  for (let i = 0; i < RATE_LIMIT; i++) assert.ok(allowed("ann", 1000));
  assert.equal(allowed("ann", 1001), false);
  assert.ok(allowed("bob", 1001));
  assert.ok(allowed("ann", 62_000));
});
test("a used up allowance says so and still shows what was found", async () => {
  const r = await ask("What was gross profit in FY2025?", setup(new Error("quota")).env);
  assert.equal(r.status, 503);
  const body = await r.json();
  assert.match(body.error, /free AI allowance/);
  assert.ok(body.sources.length);
});
test("only the public demo files are in the index", () => {
  assert.deepEqual([...new Set(CHUNKS.map((c) => c.source))].sort(), ["finance-annual-report-sample.md", "public-jobs-demo.json"]);
  assert.doesNotMatch(CHUNKS.map((c) => c.content).join("\n"), /<\/?(strong|br|li|ul|p)\b/);
});
