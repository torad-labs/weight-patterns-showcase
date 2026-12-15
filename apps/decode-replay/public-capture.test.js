import {test} from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {publicBundle} from "./public-capture.mjs";
import {normalizeBundle} from "./model.mjs";
import {normalizeInternalCapture} from "./internal-model.mjs";
import {worldPlan} from "./world-model.mjs";

const read = name => JSON.parse(readFileSync(
  new URL("../decode-machine/public/replay/" + name + ".json", import.meta.url), "utf8"));
const raw = read("gemma4-e2b");
const anatomy = read("anatomy");

test("the shipped machine snapshots open with their original block clocks and KV owners", () => {
  const bundle = normalizeBundle(publicBundle(raw, anatomy));
  assert.equal(bundle.timelines.length, raw.captures.length);
  for (const [index, item] of bundle.timelines.entries()) {
    const orig = raw.captures[index];
    const {replay} = normalizeInternalCapture(item);
    const plan = worldPlan(replay, item.captureTopology);
    assert.deepEqual(plan.topology.owners, orig.layers.map(l => String(l.owner)));
    assert.equal(replay.steps.length, orig.steps.length);
    assert.equal(replay.steps[0].observations[0].cycles, null);
    assert.equal(replay.steps[0].observations[0].start, orig.steps[0].observations[0][1]);
    assert.equal(replay.layers.length, orig.layers.length);
    assert.deepEqual(item.events, []);
  }
});

test("a different assembly must not be attributed to the shipped replay", () => {
  assert.throws(() => publicBundle(raw, {...anatomy, revision:"other"}), /source revision/);
});
