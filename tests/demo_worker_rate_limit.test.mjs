// node --test tests/demo_worker_rate_limit.test.mjs
import { test } from "node:test";
import assert from "node:assert";
import * as worker from "../demo-worker/index.js";

const { RATE_LIMIT, allowed } = worker;
const WINDOW_MS = 60_000;
const T0 = 1_000_000;

function useUp(visitor, now) {
  for (let i = 0; i < RATE_LIMIT; i++) assert.equal(allowed(visitor, now), true);
  assert.equal(allowed(visitor, now), false);
}

test("the visitor map stays bounded", () => {
  for (let i = 0; i < 5005; i++) assert.equal(allowed(`bounded-${i}`, T0), true);
  assert.equal(typeof worker.rateLimitSize, "function");
  assert.ok(worker.rateLimitSize() <= 5000);
});

test("a visitor who used the limit is still refused when the map is full", () => {
  const now = T0 + WINDOW_MS;
  useUp("kept", now);
  for (let i = 0; i < 5001; i++) assert.equal(allowed(`full-${i}`, now + 1), true);
  assert.equal(allowed("kept", now + 2), false);
});

test("visitors outside the window are removed when the map is full", () => {
  const old = T0 + 2 * WINDOW_MS + 1;
  useUp("stale", old);
  const later = old + WINDOW_MS + 1;
  for (let i = 0; i < 5001; i++) assert.equal(allowed(`later-${i}`, later), true);
  assert.equal(allowed("stale", old + 1), true);
});
